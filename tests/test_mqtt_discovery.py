"""Home Assistant MQTT discovery: opt-in retained configs, scene select, cleanup, with a mocked client."""

from __future__ import annotations

import json

import pytest
from test_engine import Clock, add_scene, simple_setup

from chromaflow.engine import Engine
from chromaflow.models import MqttSettings
from chromaflow.mqtt import MqttBridge
from chromaflow.storage import Store


class Info:
    def wait_for_publish(self, timeout=None):
        pass


class FakeClient:
    def __init__(self):
        self.published: list[tuple[str, str, bool]] = []

    def publish(self, topic, payload, retain=False):
        self.published.append((topic, payload, retain))
        return Info()

    def subscribe(self, topics):
        self.subscribed = topics

    def disconnect(self):
        pass

    def loop_stop(self):
        pass

    def retained(self):
        """What a broker would hold: last retained payload per topic, empty payloads deleted."""
        out = {}
        for topic, payload, retain in self.published:
            if retain:
                if payload == "":
                    out.pop(topic, None)
                else:
                    out[topic] = payload
        return out


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "ha.db")
    yield s
    s.close()


def bridge_for(store, **mqtt):
    simple_setup(store, {})
    add_scene(store, "sA", "g", "red")
    store.put("scenes", {"id": "sB", "name": "Evening", "assignments": [
        {"group_id": "g", "effect_id": "red", "priority": 0, "brightness": 1.0}]})
    set_mqtt(store, **{"enabled": True, "host": "127.0.0.1", **mqtt})
    eng = Engine(store, clock=Clock(0.0), send_enabled=False)
    br = MqttBridge(eng, store)
    cl = FakeClient()
    br.client, br.connected, br._prefix = cl, True, "chromaflow"
    br._signature = br._signature_of(store.get_settings()["mqtt"])
    return br, cl, eng


def set_mqtt(store, **kw):
    """store.set_settings replaces the whole mqtt section (the API merges); merge here like the API does."""
    store.set_settings({"mqtt": {**store.get_settings()["mqtt"], **kw}})


def configs(cl):
    return {t: json.loads(p) for t, p in cl.retained().items() if t.startswith("homeassistant/")}


def test_settings_defaults_off_and_validation():
    s = MqttSettings()
    assert s.ha_discovery is False and s.ha_discovery_prefix == "homeassistant"
    assert MqttSettings(ha_discovery_prefix="/ha/").ha_discovery_prefix == "ha"
    for bad in ("", "a/#", "a b", "+"):
        with pytest.raises(Exception):
            MqttSettings(ha_discovery_prefix=bad)
    assert MqttSettings.model_validate({"enabled": True}).ha_discovery is False  # old stored settings


def test_disabled_by_default_publishes_nothing_extra(store):
    br, cl, _ = bridge_for(store)
    br.publish_state(force=True)
    assert [t for t, _, _ in cl.published] == ["chromaflow/state"]
    assert br.status()["ha_discovery"] is False and br.status()["ha_entities"] == 0


def test_discovery_publishes_retained_entities(store):
    br, cl, eng = bridge_for(store, ha_discovery=True)
    br.publish_state(force=True)
    cfgs = configs(cl)
    assert set(cfgs) == {
        "homeassistant/number/chromaflow/master_brightness/config",
        "homeassistant/switch/chromaflow/blackout/config",
        "homeassistant/switch/chromaflow/paused/config",
        "homeassistant/select/chromaflow/scene/config",
        "homeassistant/button/chromaflow/release/config",
    }
    assert all(r for t, _, r in cl.published if t.startswith("homeassistant/"))  # every config is retained
    bright = cfgs["homeassistant/number/chromaflow/master_brightness/config"]
    assert bright["command_topic"] == "chromaflow/brightness/set" and bright["state_topic"] == "chromaflow/state"
    assert bright["min"] == 0 and bright["max"] == 100 and bright["unique_id"] == "chromaflow_master_brightness"
    assert bright["availability_topic"] == "chromaflow/availability"
    assert bright["device"]["identifiers"] == ["chromaflow"]
    black = cfgs["homeassistant/switch/chromaflow/blackout/config"]
    assert black["command_topic"] == "chromaflow/blackout/set" and black["payload_on"] == "on"
    scene = cfgs["homeassistant/select/chromaflow/scene/config"]
    assert scene["options"] == ["off", "Evening", "sA"] and scene["command_topic"] == "chromaflow/scene/set"
    assert cfgs["homeassistant/button/chromaflow/release/config"]["command_topic"] == "chromaflow/release/set"
    assert cl.retained()["chromaflow/scene/active"] == "off"
    assert br.status()["ha_entities"] == 5
    # steady state: nothing is re-published when nothing changed
    n = len(cl.published)
    br.publish_state()
    br.publish_state()
    assert [t for t, _, _ in cl.published[n:] if t.startswith("homeassistant/")] == []
    eng.activate_scene("sB")
    br.publish_state(force=True)
    assert cl.retained()["chromaflow/scene/active"] == "Evening"
    eng.stop_scene()
    br.publish_state(force=True)
    assert cl.retained()["chromaflow/scene/active"] == "off"


def test_scene_list_changes_update_the_select_options(store):
    br, cl, _ = bridge_for(store, ha_discovery=True)
    br.publish_state(force=True)
    store.put("scenes", {"id": "sC", "name": "Zeta", "assignments": [
        {"group_id": "g", "effect_id": "red", "priority": 0, "brightness": 1.0}]})
    br.publish_state(force=True)
    assert configs(cl)["homeassistant/select/chromaflow/scene/config"]["options"] == ["off", "Evening", "sA", "Zeta"]
    store.delete("scenes", "sC")
    br.publish_state(force=True)
    assert configs(cl)["homeassistant/select/chromaflow/scene/config"]["options"] == ["off", "Evening", "sA"]


def test_duplicate_scene_names_get_the_id_appended_and_commands_resolve_names(store):
    br, cl, eng = bridge_for(store, ha_discovery=True)
    store.put("scenes", {"id": "sD", "name": "Evening", "assignments": [
        {"group_id": "g", "effect_id": "red", "priority": 0, "brightness": 1.0}]})
    labels = [label for label, _ in br.scene_options()]
    assert "Evening [sB]" in labels and "Evening [sD]" in labels
    br._cmd_scene("Evening [sD]")
    assert eng.active_scene_id == "sD"
    br._cmd_scene("sA")  # ids keep working
    assert eng.active_scene_id == "sA"
    br._cmd_scene("evening [sb]")
    assert eng.active_scene_id == "sB"
    br._cmd_scene("off")
    assert eng.active_scene_id is None
    store.delete("scenes", "sD")
    br._cmd_scene("Evening")  # unique again
    assert eng.active_scene_id == "sB"


def test_custom_prefixes_and_node_id(store):
    br, cl, _ = bridge_for(store, ha_discovery=True, ha_discovery_prefix="ha", client_id="my client!")
    br.publish_state(force=True)
    topics = set(cl.retained())
    assert "ha/number/my_client_/master_brightness/config" in topics
    assert json.loads(cl.retained()["ha/number/my_client_/master_brightness/config"])["unique_id"] == "my_client__master_brightness"


def test_turning_discovery_off_removes_every_retained_entity(store):
    br, cl, _ = bridge_for(store, ha_discovery=True)
    br.publish_state(force=True)
    assert configs(cl)
    set_mqtt(store, ha_discovery=False)
    br.publish_state(force=True)
    assert configs(cl) == {} and "chromaflow/scene/active" not in cl.retained()
    assert br.status()["ha_entities"] == 0
    n = len(cl.published)
    br.publish_state(force=True)
    assert [t for t, _, _ in cl.published[n:]] == ["chromaflow/state"]  # no repeated cleanup


def test_changing_the_discovery_prefix_moves_the_entities(store):
    br, cl, _ = bridge_for(store, ha_discovery=True)
    br.publish_state(force=True)
    set_mqtt(store, ha_discovery_prefix="ha2")
    br.publish_state(force=True)
    topics = set(cl.retained())
    assert not any(t.startswith("homeassistant/") for t in topics)
    assert any(t.startswith("ha2/select/") for t in topics)


def test_disabling_mqtt_clears_discovery_but_a_plain_restart_keeps_it(store):
    br, cl, _ = bridge_for(store, ha_discovery=True)
    br.publish_state(force=True)
    assert configs(cl)
    # a changed broker setting with discovery still on keeps the entities (the new client re-sends them)
    set_mqtt(store, host="10.0.0.9")
    br.sync()
    assert configs(cl)
    br2, cl2, _ = bridge_for(store, ha_discovery=True, host="127.0.0.1")
    br2.publish_state(force=True)
    set_mqtt(store, enabled=False)
    br2.sync()
    assert configs(cl2) == {}
    assert br2.client is None


def test_reconnect_republishes_the_configs(store):
    br, cl, _ = bridge_for(store, ha_discovery=True)
    br.publish_state(force=True)
    cl.published.clear()
    br._on_connect(cl, None, None, 0)
    br.publish_state(force=True)
    assert len(configs(cl)) == 5 and cl.retained()["chromaflow/availability"] == "online"


def test_publish_errors_are_reported_not_raised(store):
    br, cl, _ = bridge_for(store, ha_discovery=True)

    original = cl.publish

    def boom(topic, payload, retain=False):
        if topic.startswith("homeassistant/"):
            raise RuntimeError("broker gone")
        return original(topic, payload, retain)

    cl.publish = boom
    br.publish_state(force=True)
    assert "home assistant discovery" in br.last_error


def test_commands_from_home_assistant_payloads(store):
    br, cl, eng = bridge_for(store, ha_discovery=True)
    br._cmd_brightness("37.0")
    assert store.get_settings()["master_brightness"] == pytest.approx(0.37)
    state = eng.state()
    assert "master_brightness" in state and "blackout" in state and "paused" in state  # fields the templates read


def test_stale_entities_are_removed_after_a_reconnect_with_new_prefixes(store):
    br, cl, _ = bridge_for(store, ha_discovery=True)
    br.publish_state(force=True)
    # prefix + discovery prefix change together: a new client replaces the old one
    set_mqtt(store, topic_prefix="newp", ha_discovery_prefix="ha3")
    br.sync()  # tears the old client down (discovery stays enabled, so nothing is cleared yet)
    cl2 = FakeClient()
    br.client, br.connected, br._prefix = cl2, True, "newp"
    br._on_connect(cl2, None, None, 0)
    br.publish_state(force=True)
    kept = cl2.retained()
    assert any(t.startswith("ha3/select/") for t in kept)
    cleared = [t for t, p, _ in cl2.published if p == "" and t.startswith("homeassistant/")]
    assert len(cleared) == 5


def test_api_settings_round_trip_for_discovery(store):
    from fastapi.testclient import TestClient

    from chromaflow.api import create_app

    app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        r = c.put("/api/settings", json={"mqtt": {"ha_discovery": True, "ha_discovery_prefix": "ha"}})
        assert r.status_code == 200 and r.json()["mqtt"]["ha_discovery"] is True
        assert c.put("/api/settings", json={"mqtt": {"ha_discovery_prefix": "bad/#"}}).status_code == 400
        assert c.get("/api/settings").json()["mqtt"]["ha_discovery_prefix"] == "ha"
        assert c.get("/api/diagnostics").json()["mqtt"]["ha_discovery"] is True
