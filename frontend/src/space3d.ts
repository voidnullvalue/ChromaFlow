import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";

export interface DimPlacement {
  placement_id: string;
  fixture_id: string;
  fixture_name: string;
  device_id: string;
  profile: string;
  pixel_count: number;
  start_pixel: number;
  reverse?: boolean;
  position: number[];
  rotation: number[];
  geometry: any;
  coverage?: any;
  visible?: boolean;
  points: number[][];
}

export interface WorldSpaceInfo {
  id: string;
  name: string;
  current: boolean;
  space: any;
  room_corners: number[][];
  floor_polygon: number[][];
}

export interface SpaceGeometryData {
  space: any;
  placements: DimPlacement[];
  room_corners: number[][];
  floor_polygon?: number[][];
  world_spaces?: WorldSpaceInfo[];
}

export type ViewMode = "persp" | "top" | "front" | "side";
export type GizmoMode = "translate" | "rotate" | "scale";
export type TransformKind = "translate" | "rotate" | "scale";

export interface TransformUpdate {
  placementId: string;
  kind: TransformKind;
  data: { position?: [number, number, number]; rotation?: [number, number, number]; scale?: [number, number, number] };
}

export interface Space3DCallbacks {
  onSelect?: (placementId: string | null, additive?: boolean) => void;
  onSelectSpace?: (spaceId: string) => void;
  onTransform?: (
    placementId: string,
    kind: TransformKind,
    data: { position?: [number, number, number]; rotation?: [number, number, number]; scale?: [number, number, number] },
  ) => void;
  onTransformMany?: (updates: TransformUpdate[], kind: TransformKind) => void;
}

interface Entry {
  data: DimPlacement;
  mesh: THREE.Points;
  material: THREE.PointsMaterial;
  halo: THREE.Points;
  haloMaterial: THREE.PointsMaterial;
  accent: THREE.Color;
  accentCss: string;
  colors: Float32Array;
  positions: Float32Array;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function roomToWorld(p: number[], space: any): THREE.Vector3 {
  const origin = space.origin || [0, 0, 0];
  const yaw = ((space.yaw || 0) * Math.PI) / 180;
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  // matches backend: x' = c*x + s*z ; z' = -s*x + c*z
  return new THREE.Vector3(origin[0] + c * p[0] + s * p[2], origin[1] + p[1], origin[2] - s * p[0] + c * p[2]);
}

function worldToRoom(w: THREE.Vector3, space: any): number[] {
  const origin = space.origin || [0, 0, 0];
  const yaw = ((space.yaw || 0) * Math.PI) / 180;
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  const dx = w.x - origin[0];
  const dz = w.z - origin[2];
  // inverse yaw: x = c*x' - s*z' ; z = s*x' + c*z'
  return [round3(c * dx - s * dz), round3(w.y - origin[1]), round3(s * dx + c * dz)];
}

function setGeometryPoints(points: number[][], offset: THREE.Vector3): THREE.BufferGeometry {
  const pos = new Float32Array(points.length * 3);
  for (let i = 0; i < points.length; i++) {
    pos[i * 3] = points[i][0] - offset.x;
    pos[i * 3 + 1] = points[i][1] - offset.y;
    pos[i * 3 + 2] = points[i][2] - offset.z;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  return geo;
}

export class Space3D {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private persp: THREE.PerspectiveCamera;
  private ortho: THREE.OrthographicCamera;
  private camera: THREE.PerspectiveCamera | THREE.OrthographicCamera;
  private controls: OrbitControls;
  private transform: TransformControls;
  private transformHelper: any;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private pointerDown: { x: number; y: number } | null = null;
  private labelLayer: HTMLElement;
  private labels = new Map<string, HTMLElement>();
  private entries = new Map<string, Entry>();
  private colorMap: Record<string, number[][]> = {};
  private roomGroup = new THREE.Group();
  private contextGroup = new THREE.Group();
  private fixturesGroup = new THREE.Group();
  private pivot = new THREE.Group();
  private pivotMesh: THREE.Points | null = null;
  private pivotMaterial: THREE.PointsMaterial | null = null;
  private pivotHalo: THREE.Points | null = null;
  private pivotHaloMaterial: THREE.PointsMaterial | null = null;
  private extras: THREE.Object3D[] = [];
  private radius = 4;
  private orthoHalfH = 3;
  private autoFit = true;
  private spaceSig = "";
  private selectedId: string | null = null;
  private selectedIds = new Set<string>();
  private worldSpaces: WorldSpaceInfo[] = [];
  private roomLabels = new Map<string, HTMLElement>();
  private showAllRooms = true;
  private dragStart: { pivotPos: THREE.Vector3; pivotQuat: THREE.Quaternion; pivotScale: THREE.Vector3; entries: Map<string, { position: number[]; rotation: number[] }> } | null = null;
  private viewMode: ViewMode = "persp";
  private gizmoMode: GizmoMode = "translate";
  private snapEnabled = true;
  private gridSize = 0.25;
  private space: any = null;
  private center = new THREE.Vector3(2.5, 1.5, 2);
  private extent = 6;
  private callbacks: Space3DCallbacks;
  private raf = 0;
  private resizeObs: ResizeObserver;
  private disposed = false;
  private dragging = false;
  private commitPending = false;
  private defaultColor = new THREE.Color("#7c8cff");

  constructor(container: HTMLElement, callbacks: Space3DCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x0a0d16, 1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.className = "space-canvas";
    container.appendChild(this.renderer.domElement);
    this.labelLayer = document.createElement("div");
    this.labelLayer.className = "space-labels";
    container.appendChild(this.labelLayer);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a0d16);
    this.persp = new THREE.PerspectiveCamera(48, 1, 0.03, 600);
    this.ortho = new THREE.OrthographicCamera(-3, 3, 2, -2, -200, 600);
    this.camera = this.persp;
    this.persp.position.set(6.5, 5, -6);
    this.persp.lookAt(this.center);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.4;
    this.controls.maxDistance = 80;
    this.controls.target.copy(this.center);
    this.controls.update();
    this.controls.addEventListener("start", () => {
      // User took over the camera; stop auto-fitting on resize.
      this.autoFit = this.viewMode !== "persp";
      if (this.viewMode === "persp") this.autoFit = false;
    });

    this.transform = new TransformControls(this.camera as any, this.renderer.domElement);
    this.transformHelper = typeof (this.transform as any).getHelper === "function" ? (this.transform as any).getHelper() : this.transform;
    this.scene.add(this.transformHelper);
    this.transform.setSize(0.85);
    this.transform.addEventListener("dragging-changed", (ev: any) => {
      this.dragging = !!ev.value;
      this.controls.enabled = !ev.value;
      if (ev.value) {
        this.dragStart = {
          pivotPos: this.pivot.position.clone(),
          pivotQuat: this.pivot.quaternion.clone(),
          pivotScale: this.pivot.scale.clone(),
          entries: new Map(),
        };
        for (const id of this.selectedIds) {
          const e = this.entries.get(id);
          if (e && e.data.visible !== false) {
            this.dragStart.entries.set(id, {
              position: [...(e.data.position || [0, 0, 0])],
              rotation: [...(e.data.rotation || [0, 0, 0])],
            });
          }
        }
      } else if (this.commitPending) {
        this.commitPending = false;
        this.commitTransform();
        this.dragStart = null;
      }
    });
    this.transform.addEventListener("objectChange", () => {
      this.commitPending = true;
    });

    this.pivot.visible = false;
    this.scene.add(this.pivot);
    this.scene.add(this.roomGroup);
    this.scene.add(this.contextGroup);
    this.scene.add(this.fixturesGroup);

    this.renderer.domElement.addEventListener("pointerdown", this.onPointerDown);
    this.renderer.domElement.addEventListener("pointerup", this.onPointerUp);

    this.resizeObs = new ResizeObserver(() => this.resize());
    this.resizeObs.observe(container);
    this.resize();
    this.animate();
  }

  // ------------------------------------------------------------------ transforms helpers

  private roomToWorld(p: number[]): THREE.Vector3 {
    return roomToWorld(p, this.space || {});
  }

  private worldToRoom(w: THREE.Vector3): number[] {
    return worldToRoom(w, this.space || {});
  }

  // ------------------------------------------------------------------ data

  setData(data: SpaceGeometryData): void {
    this.space = data.space;
    this.roomCorners = data.room_corners || [];
    this.worldSpaces = data.world_spaces || [];
    if (this.worldSpaces.length <= 1) this.showAllRooms = true;
    const sig = JSON.stringify([data.space?.id, data.space?.width, data.space?.height, data.space?.depth,
      data.space?.origin, data.space?.yaw, data.space?.shape, data.space?.footprint]);
    const spaceChanged = sig !== this.spaceSig;
    this.spaceSig = sig;
    this.snapEnabled = data.space?.snap !== false;
    this.gridSize = Number(data.space?.grid_size) || 0.25;
    this.updateSnap();

    this.recomputeBounds();
    this.buildRoom(data);
    this.buildContextRooms();
    this.buildFixtures(data);
    this.rebuildRoomLabels();
    if (this.selectedIds.size && [...this.selectedIds].some((id) => !this.entries.has(id))) {
      this.setSelection([...this.selectedIds].filter((id) => this.entries.has(id)));
    } else if (this.selectedId) {
      this.applySelectionVisuals();
    }
    if (spaceChanged) this.autoFit = true;
    this.applyCameraForMode(spaceChanged);
  }

  private roomCorners: number[][] = [];

  private recomputeBounds(): void {
    const pts: number[][] = [];
    const useAll = this.showAllRooms && this.worldSpaces.length > 1;
    if (useAll) {
      for (const ws of this.worldSpaces) pts.push(...(ws.room_corners || []));
    }
    if (pts.length === 0) pts.push(...(this.roomCorners || []));
    if (pts.length === 0) {
      const w = Number(this.space?.width) || 5;
      const h = Number(this.space?.height) || 3;
      const d = Number(this.space?.depth) || 4;
      pts.push([0, 0, 0], [w, h, d]);
    }
    const box = new THREE.Box3();
    for (const c of pts) box.expandByPoint(new THREE.Vector3(c[0], c[1], c[2]));
    box.getCenter(this.center);
    const size = box.getSize(new THREE.Vector3());
    this.extent = Math.max(1, size.length());
    this.radius = Math.max(1, size.length() / 2);
  }

  setShowAllRooms(enabled: boolean): void {
    if (this.showAllRooms === enabled) return;
    this.showAllRooms = enabled;
    this.recomputeBounds();
    this.buildContextRooms();
    this.rebuildRoomLabels();
    this.applyCameraForMode(true);
  }

  getShowAllRooms(): boolean {
    return this.showAllRooms;
  }

  private disposeGroup(group: THREE.Group): void {
    for (const child of [...group.children]) {
      group.remove(child);
      child.traverse((obj: any) => {
        if (obj.geometry) obj.geometry.dispose?.();
        if (obj.material) {
          if (Array.isArray(obj.material)) obj.material.forEach((m: any) => m.dispose?.());
          else obj.material.dispose?.();
        }
      });
    }
  }

  private buildRoom(data: SpaceGeometryData): void {
    this.disposeGroup(this.roomGroup);
    const space = data.space;
    const w = Number(space.width) || 5;
    const h = Number(space.height) || 3;
    const d = Number(space.depth) || 4;
    const yawRad = ((space.yaw || 0) * Math.PI) / 180;
    const origin = space.origin || [0, 0, 0];

    // Floor grid aligned to the room, slightly larger
    const size = Math.max(w, d) * 1.35;
    const divisions = Math.max(4, Math.min(90, Math.round(size / Math.max(this.gridSize, 0.1))));
    const grid = new THREE.GridHelper(size, divisions, 0x3b4a6b, 0x1c2740);
    const gm = grid.material as THREE.Material;
    gm.transparent = true;
    gm.opacity = 0.55;
    gm.depthWrite = false;
    grid.position.set(origin[0] + w / 2, origin[1] + 0.002, origin[2] + d / 2);
    grid.rotation.y = yawRad;
    this.roomGroup.add(grid);

    const isPoly = space?.shape === "polygon" && Array.isArray(space?.footprint) && space.footprint.length >= 3;
    if (isPoly) {
      const grp = new THREE.Group();
      grp.position.set(origin[0], origin[1], origin[2]);
      grp.rotation.y = yawRad;
      const contour = (space.footprint as number[][]).map(([x, z]) => new THREE.Vector2(x, z));
      const tris = THREE.ShapeUtils.triangulateShape(contour, []);
      const pos: number[] = [];
      for (const tri of tris) {
        for (const idx of tri) {
          pos.push(contour[idx].x, 0, contour[idx].y);
        }
      }
      const floorGeo = new THREE.BufferGeometry();
      floorGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pos), 3));
      floorGeo.computeVertexNormals();
      const floorMat = new THREE.MeshBasicMaterial({ color: 0x0d1526, transparent: true, opacity: 0.65, side: THREE.DoubleSide, depthWrite: false });
      const floor = new THREE.Mesh(floorGeo, floorMat);
      floor.position.y = 0.001;
      grp.add(floor);

      const lineVerts: number[] = [];
      const n = contour.length;
      for (let i = 0; i < n; i++) {
        const a = contour[i];
        const b = contour[(i + 1) % n];
        // floor outline
        lineVerts.push(a.x, 0, a.y, b.x, 0, b.y);
        // ceiling outline
        lineVerts.push(a.x, h, a.y, b.x, h, b.y);
        // vertical corner posts
        lineVerts.push(a.x, 0, a.y, a.x, h, a.y);
      }
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(lineVerts), 3));
      const lineMat = new THREE.LineBasicMaterial({ color: 0x7d96c4, transparent: true, opacity: 0.9 });
      grp.add(new THREE.LineSegments(lineGeo, lineMat));
      this.roomGroup.add(grp);
    } else {
      // Floor tinted plane
      const floorGeo = new THREE.PlaneGeometry(w, d);
      const floorMat = new THREE.MeshBasicMaterial({ color: 0x0d1526, transparent: true, opacity: 0.65, side: THREE.DoubleSide, depthWrite: false });
      const floor = new THREE.Mesh(floorGeo, floorMat);
      const floorCenter = roomToWorld([w / 2, 0, d / 2], space);
      floor.position.copy(floorCenter);
      floor.position.y += 0.001;
      floor.rotation.x = -Math.PI / 2;
      floor.rotation.z = -yawRad;
      this.roomGroup.add(floor);

      // Room wireframe box
      const boxGeo = new THREE.BoxGeometry(w, h, d);
      const edges = new THREE.EdgesGeometry(boxGeo);
      boxGeo.dispose();
      const lineMat = new THREE.LineBasicMaterial({ color: 0x6f88b8, transparent: true, opacity: 0.85 });
      const roomBox = new THREE.LineSegments(edges, lineMat);
      const roomCenter = roomToWorld([w / 2, h / 2, d / 2], space);
      roomBox.position.copy(roomCenter);
      roomBox.rotation.y = yawRad;
      this.roomGroup.add(roomBox);
    }

    // Wall corner posts slightly emphasized? Origin marker
    const axes = new THREE.AxesHelper(0.5);
    axes.position.set(origin[0], origin[1] + 0.01, origin[2]);
    axes.rotation.y = yawRad;
    (axes.material as THREE.Material).transparent = true;
    (axes.material as THREE.Material).opacity = 0.7;
    this.roomGroup.add(axes);
  }

  private buildContextRooms(): void {
    this.disposeGroup(this.contextGroup);
    if (!this.showAllRooms || this.worldSpaces.length <= 1) return;
    const lineMat = new THREE.LineBasicMaterial({ color: 0x2c3a55, transparent: true, opacity: 0.45 });
    for (const ws of this.worldSpaces) {
      if (ws.current || ws.id === this.space?.id) continue;
      const floor = ws.floor_polygon || [];
      if (!floor.length) continue;
      const h = Number(ws.space?.height) || 3;
      const verts: number[] = [];
      const n = floor.length;
      for (let i = 0; i < n; i++) {
        const a = floor[i];
        const b = floor[(i + 1) % n];
        verts.push(a[0], a[1], a[2], b[0], b[1], b[2]);
        verts.push(a[0], a[1] + h, a[2], b[0], b[1] + h, b[2]);
        verts.push(a[0], a[1], a[2], a[0], a[1] + h, a[2]);
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(verts), 3));
      this.contextGroup.add(new THREE.LineSegments(geo, lineMat));
    }
  }

  private rebuildRoomLabels(): void {
    for (const el of this.roomLabels.values()) el.remove();
    this.roomLabels.clear();
    if (!this.showAllRooms || this.worldSpaces.length <= 1) return;
    for (const ws of this.worldSpaces) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "room-label" + (ws.id === this.space?.id ? " active" : "");
      btn.textContent = ws.name;
      btn.title = "Switch to this room";
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this.callbacks.onSelectSpace?.(ws.id);
      });
      this.labelLayer.appendChild(btn);
      this.roomLabels.set(ws.id, btn);
    }
  }

  private clearExtras(): void {
    /* extras (coverage wireframes) are disposed on fixture rebuild */
  }

  private buildFixtures(data: SpaceGeometryData): void {
    this.fixturesGroup.clear();
    for (const obj of this.extras) {
      obj.traverse((o: any) => {
        o.geometry?.dispose?.();
        if (Array.isArray(o.material)) o.material.forEach((m: any) => m.dispose?.());
        else o.material?.dispose?.();
      });
    }
    this.extras = [];
    for (const e of this.entries.values()) {
      e.mesh.geometry.dispose();
      e.material.dispose();
      e.haloMaterial.dispose();
    }
    this.entries.clear();
    for (const [id, el] of this.labels) {
      el.remove();
      this.labels.delete(id);
    }
    const space = data.space;
    const yaw = (((space?.yaw || 0) * Math.PI) / 180);

    for (const pl of data.placements) {
      const accentCss = (pl as any).accent || "#8b9cff";
      const accent = new THREE.Color(accentCss);
      const n = pl.points.length;
      const positions = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        positions[i * 3] = pl.points[i][0];
        positions[i * 3 + 1] = pl.points[i][1];
        positions[i * 3 + 2] = pl.points[i][2];
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const colors = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        colors[i * 3] = this.defaultColor.r;
        colors[i * 3 + 1] = this.defaultColor.g;
        colors[i * 3 + 2] = this.defaultColor.b;
      }
      geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      const mat = new THREE.PointsMaterial({
        size: 0.11,
        sizeAttenuation: true,
        vertexColors: true,
        transparent: true,
        opacity: 1,
        depthWrite: false,
        toneMapped: false,
      });
      const haloMat = new THREE.PointsMaterial({
        size: 0.2,
        sizeAttenuation: true,
        color: accent,
        transparent: true,
        opacity: 0.34,
        depthWrite: false,
        toneMapped: false,
      });
      const halo = new THREE.Points(geo, haloMat);
      halo.frustumCulled = false;
      halo.renderOrder = -1;
      halo.userData.placementId = pl.placement_id;
      const mesh = new THREE.Points(geo, mat);
      mesh.frustumCulled = false;
      mesh.userData.placementId = pl.placement_id;
      const vis = pl.visible !== false;
      mesh.visible = vis;
      halo.visible = vis;
      this.fixturesGroup.add(halo);
      this.fixturesGroup.add(mesh);

      // Coverage footprint box for single-emitter projections
      if ((pl as any).coverage) {
        const cov = (pl as any).coverage;
        const sizeV = new THREE.Vector3(cov.size[0], cov.size[1], cov.size[2]);
        const boxGeo = new THREE.BoxGeometry(Math.max(sizeV.x, 0.04), Math.max(sizeV.y, 0.04), Math.max(sizeV.z, 0.04));
        const edges = new THREE.EdgesGeometry(boxGeo);
        boxGeo.dispose();
        const lineMat = new THREE.LineBasicMaterial({ color: accent, transparent: true, opacity: 0.85 });
        const wire = new THREE.LineSegments(edges, lineMat);
        wire.position.copy(roomToWorld(cov.center, space));
        wire.rotation.y = yaw;
        wire.visible = vis;
        this.fixturesGroup.add(wire);
        this.extras.push(wire);
      }

      // label
      const label = document.createElement("button");
      label.type = "button";
      label.className = "space-label";
      label.textContent = pl.fixture_name;
      label.style.borderLeftColor = accentCss;
      label.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const me = ev as MouseEvent;
        this.callbacks.onSelect?.(pl.placement_id, me.ctrlKey || me.metaKey || me.shiftKey);
      });
      this.labelLayer.appendChild(label);
      this.labels.set(pl.placement_id, label);

      this.entries.set(pl.placement_id, {
        data: pl,
        mesh,
        material: mat,
        halo,
        haloMaterial: haloMat,
        accent,
        accentCss,
        colors,
        positions,
      });
    }
    this.paintColors();
    this.applyMaterialView();
  }

  private paintColors(): void {
    for (const entry of this.entries.values()) {
      const pixels = this.colorMap[entry.data.fixture_id];
      const colors = entry.colors;
      const n = colors.length / 3;
      for (let i = 0; i < n; i++) {
        let c: THREE.Color;
        if (pixels && pixels.length > 0) {
          const px = pixels[Math.min(i, pixels.length - 1)];
          c = new THREE.Color().setRGB(px[0] / 255, px[1] / 255, px[2] / 255, THREE.SRGBColorSpace);
        } else {
          c = this.defaultColor;
        }
        colors[i * 3] = c.r;
        colors[i * 3 + 1] = c.g;
        colors[i * 3 + 2] = c.b;
      }
      const attr = entry.mesh.geometry.getAttribute("color") as THREE.BufferAttribute;
      attr.needsUpdate = true;
    }
    if (this.pivotMesh && this.selectedId) {
      const entry = this.entries.get(this.selectedId);
      if (entry) {
        const attr = this.pivotMesh.geometry.getAttribute("color") as THREE.BufferAttribute | undefined;
        if (attr) {
          (attr.array as Float32Array).set(entry.colors);
          attr.needsUpdate = true;
        }
      }
    }
  }

  setColors(fixtures: Record<string, number[][]>): void {
    this.colorMap = fixtures || {};
    this.paintColors();
  }

  // ------------------------------------------------------------------ selection & gizmo

  private clearPivot(): void {
    const geo = this.pivotMesh?.geometry ?? null;
    if (this.pivotMesh) this.pivot.remove(this.pivotMesh);
    if (this.pivotHalo) this.pivot.remove(this.pivotHalo);
    this.pivotMesh = null;
    this.pivotHalo = null;
    if (geo) geo.dispose();
    this.pivotMaterial?.dispose();
    this.pivotMaterial = null;
    this.pivotHaloMaterial?.dispose();
    this.pivotHaloMaterial = null;
  }

  private selectInternal(id: string): void {
    const entry = this.entries.get(id);
    if (!entry) return;
    this.selectedId = id;
    if (!this.selectedIds.has(id)) this.selectedIds.add(id);
    // Restore normal meshes for all, then hide the selected primary's own meshes
    for (const [eid, e] of this.entries) {
      const vis = eid !== id && e.data.visible !== false;
      e.mesh.visible = vis;
      e.halo.visible = vis;
    }
    // Pivot at the placement's world position (room-local position transformed)
    const worldPos = this.roomToWorld(entry.data.position || [0, 0, 0]);
    this.pivot.position.copy(worldPos);
    this.pivot.rotation.set(0, 0, 0, "ZYX");
    this.pivot.scale.set(1, 1, 1);
    this.pivot.quaternion.identity();
    this.clearPivot();
    const geo = setGeometryPoints(entry.data.points, worldPos);
    const colors = new Float32Array(entry.colors);
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({
      size: 0.15,
      sizeAttenuation: true,
      vertexColors: true,
      transparent: true,
      opacity: 1,
      depthWrite: false,
      toneMapped: false,
    });
    const haloMat = new THREE.PointsMaterial({
      size: 0.27,
      sizeAttenuation: true,
      color: entry.accent,
      transparent: true,
      opacity: 0.4,
      depthWrite: false,
      toneMapped: false,
    });
    this.pivotMaterial = mat;
    this.pivotHaloMaterial = haloMat;
    this.pivotHalo = new THREE.Points(geo, haloMat);
    this.pivotHalo.frustumCulled = false;
    this.pivotHalo.renderOrder = -1;
    this.pivotMesh = new THREE.Points(geo, mat);
    this.pivotMesh.frustumCulled = false;
    this.pivot.add(this.pivotHalo);
    this.pivot.add(this.pivotMesh);
    const vis = entry.data.visible !== false;
    this.pivot.visible = vis;
    this.pivotMesh.visible = vis;
    this.pivotHalo.visible = vis;
    this.applyMaterialView();

    if (!vis) {
      this.transform.detach();
    } else {
      this.transform.attach(this.pivot);
      this.transform.setMode(this.gizmoMode);
    }
    this.updateSnap();
    this.updateSelectionLabels();
  }

  setSelection(ids: string[]): void {
    const uniq = [...new Set(ids)].filter((id) => this.entries.has(id));
    this.selectedIds = new Set(uniq);
    this.selectedId = uniq.length ? uniq[uniq.length - 1] : null;
    this.applySelectionVisuals();
  }

  getSelection(): string[] {
    return [...this.selectedIds];
  }

  private updateSelectionLabels(): void {
    for (const [lid, lab] of this.labels) {
      lab.classList.toggle("selected", this.selectedIds.has(lid));
      lab.classList.toggle("primary", lid === this.selectedId);
    }
  }

  private applySelectionVisuals(): void {
    for (const e of this.entries.values()) {
      e.mesh.visible = e.data.visible !== false;
      e.halo.visible = e.data.visible !== false;
    }
    if (!this.selectedId) {
      this.transform.detach();
      this.clearPivot();
      this.pivot.visible = false;
      this.updateSelectionLabels();
      return;
    }
    this.selectInternal(this.selectedId);
  }

  setSelected(id: string | null): void {
    this.setSelection(id ? [id] : []);
  }

  setGizmoMode(mode: GizmoMode): void {
    this.gizmoMode = mode;
    this.transform.setMode(mode);
  }

  setSnap(enabled: boolean, gridSize?: number): void {
    this.snapEnabled = enabled;
    if (gridSize) this.gridSize = gridSize;
    this.updateSnap();
  }

  private updateSnap(): void {
    if (this.snapEnabled) {
      this.transform.setTranslationSnap(this.gridSize);
      this.transform.setRotationSnap((15 * Math.PI) / 180);
      this.transform.setScaleSnap(0.05);
    } else {
      this.transform.setTranslationSnap(null);
      this.transform.setRotationSnap(null);
      this.transform.setScaleSnap(null);
    }
  }

  private commitTransform(): void {
    if (!this.selectedId) return;
    const entry = this.entries.get(this.selectedId);
    if (!entry) return;
    const id = this.selectedId;
    const updates: TransformUpdate[] = [];
    const others = [...this.selectedIds].filter((oid) => oid !== id && this.entries.has(oid));
    const yaw = ((this.space?.yaw || 0) * Math.PI) / 180;
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const worldDeltaToRoom = (d: THREE.Vector3): [number, number] => [
      round3(c * d.x - s * d.z),
      round3(s * d.x + c * d.z),
    ];
    if (this.gizmoMode === "translate") {
      const pos = this.worldToRoom(this.pivot.position) as [number, number, number];
      updates.push({ placementId: id, kind: "translate", data: { position: pos } });
      if (this.dragStart && others.length) {
        const delta = this.pivot.position.clone().sub(this.dragStart.pivotPos);
        const [drx, drz] = worldDeltaToRoom(delta);
        for (const oid of others) {
          const init = this.dragStart.entries.get(oid);
          if (!init) continue;
          updates.push({
            placementId: oid,
            kind: "translate",
            data: {
              position: [
                round3(init.position[0] + drx),
                round3(init.position[1] + delta.y),
                round3(init.position[2] + drz),
              ],
            },
          });
        }
      }
    } else if (this.gizmoMode === "rotate") {
      const qYaw = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw);
      const qYawInv = qYaw.clone().invert();
      const qRoom = qYawInv.clone().multiply(this.pivot.quaternion).multiply(qYaw);
      const euler = new THREE.Euler().setFromQuaternion(qRoom, "ZYX");
      const base = entry.data.rotation || [0, 0, 0];
      const rot: [number, number, number] = [
        round3(base[0] + (euler.x * 180) / Math.PI),
        round3(base[1] + (euler.y * 180) / Math.PI),
        round3(base[2] + (euler.z * 180) / Math.PI),
      ];
      updates.push({ placementId: id, kind: "rotate", data: { rotation: rot } });
      if (this.dragStart && others.length) {
        const dqWorld = this.pivot.quaternion.clone().multiply(this.dragStart.pivotQuat.clone().invert());
        const dqRoom = qYawInv.clone().multiply(dqWorld).multiply(qYaw);
        const de = new THREE.Euler().setFromQuaternion(dqRoom, "ZYX");
        const ddx = (de.x * 180) / Math.PI;
        const ddy = (de.y * 180) / Math.PI;
        const ddz = (de.z * 180) / Math.PI;
        for (const oid of others) {
          const init = this.dragStart.entries.get(oid);
          if (!init) continue;
          const startWorld = this.roomToWorld(init.position);
          const rel = startWorld.clone().sub(this.dragStart.pivotPos).applyQuaternion(dqWorld);
          const newWorld = this.dragStart.pivotPos.clone().add(rel);
          const newRoom = this.worldToRoom(newWorld);
          updates.push({
            placementId: oid,
            kind: "rotate",
            data: {
              rotation: [round3(init.rotation[0] + ddx), round3(init.rotation[1] + ddy), round3(init.rotation[2] + ddz)],
              position: [round3(newRoom[0]), round3(newRoom[1]), round3(newRoom[2])],
            } as any,
          });
        }
      }
    } else {
      const sVec = [round3(this.pivot.scale.x), round3(this.pivot.scale.y), round3(this.pivot.scale.z)] as [number, number, number];
      updates.push({ placementId: id, kind: "scale", data: { scale: sVec } });
      for (const oid of others) {
        updates.push({ placementId: oid, kind: "scale", data: { scale: sVec } });
      }
    }
    if (updates.length > 1 && this.callbacks.onTransformMany) {
      this.callbacks.onTransformMany(updates, this.gizmoMode);
    } else if (updates.length) {
      const u = updates[0];
      this.callbacks.onTransform?.(u.placementId, u.kind, u.data);
    }
  }

  // ------------------------------------------------------------------ camera / views

  setViewMode(mode: ViewMode): void {
    this.viewMode = mode;
    this.applyCameraForMode(true);
  }

  getViewMode(): ViewMode {
    return this.viewMode;
  }

  private applyCameraForMode(resetView: boolean): void {
    const c = this.center;
    const radius = this.radius;
    const aspect = Math.max(0.25, this.container.clientWidth / Math.max(1, this.container.clientHeight));
    const modeChanged = (this.camera === this.persp) !== (this.viewMode === "persp") || resetView;

    if (this.viewMode === "persp") {
      this.camera = this.persp;
      this.controls.enableRotate = true;
      this.controls.screenSpacePanning = false;
      this.persp.near = 0.03;
      this.persp.far = 600;
      this.persp.aspect = aspect;
      const vfov = (this.persp.fov * Math.PI) / 180;
      const hfov = 2 * Math.atan(Math.tan(vfov / 2) * aspect);
      const fitDist = (radius / Math.sin(Math.min(vfov, hfov) / 2)) * 1.12;
      if (resetView || modeChanged) {
        const dir = new THREE.Vector3(0.66, 0.5, -1.0).normalize();
        this.persp.position.copy(c).addScaledVector(dir, fitDist);
        this.persp.up.set(0, 1, 0);
        this.controls.target.copy(c);
        this.controls.update();
        this.autoFit = true;
      } else if (this.autoFit) {
        // Keep the user's orbit direction but adapt distance to the viewport aspect.
        const dir = this.persp.position.clone().sub(this.controls.target);
        if (dir.lengthSq() < 1e-6) dir.set(0.66, 0.5, -1.0);
        dir.normalize();
        const target = this.controls.target.lengthSq() < 1e-6 ? c : this.controls.target;
        this.persp.position.copy(target).addScaledVector(dir, fitDist);
      }
      this.persp.updateProjectionMatrix();
      this.controls.minDistance = Math.max(0.2, radius * 0.15);
      this.controls.maxDistance = Math.max(20, radius * 12);
    } else {
      this.camera = this.ortho;
      this.controls.enableRotate = false;
      this.controls.screenSpacePanning = true;
      if (resetView || modeChanged) {
        this.ortho.zoom = 1;
        this.controls.target.copy(c);
        this.ortho.up.set(this.viewMode === "top" ? 0 : 0, this.viewMode === "top" ? 0 : 1, this.viewMode === "top" ? -1 : 0);
        if (this.viewMode === "top") this.ortho.position.set(c.x, c.y + radius * 4, c.z + 0.0001);
        else if (this.viewMode === "front") this.ortho.position.set(c.x, c.y, c.z - radius * 4);
        else this.ortho.position.set(c.x + radius * 4, c.y, c.z);
        this.ortho.lookAt(c);
        this.controls.update();
      }
      // Fit the room bounding sphere into both dimensions on resize.
      const half = radius * 1.08;
      this.orthoHalfH = Math.max(half, half / aspect);
      this.ortho.left = -this.orthoHalfH * aspect;
      this.ortho.right = this.orthoHalfH * aspect;
      this.ortho.top = this.orthoHalfH;
      this.ortho.bottom = -this.orthoHalfH;
      this.ortho.near = -400;
      this.ortho.far = 800;
      this.ortho.updateProjectionMatrix();
    }
    this.controls.object = this.camera;
    this.transform.camera = this.camera as any;
    this.applyMaterialView();
    this.controls.update();
  }

  private applyMaterialView(): void {
    const ortho = this.viewMode !== "persp";
    for (const e of this.entries.values()) {
      e.material.sizeAttenuation = !ortho;
      e.material.size = ortho ? 6.5 : 0.105;
      e.material.needsUpdate = true;
      e.haloMaterial.sizeAttenuation = !ortho;
      e.haloMaterial.size = ortho ? 11 : 0.185;
      e.haloMaterial.needsUpdate = true;
    }
    if (this.pivotMaterial) {
      this.pivotMaterial.sizeAttenuation = !ortho;
      this.pivotMaterial.size = ortho ? 9 : 0.15;
      this.pivotMaterial.needsUpdate = true;
    }
    if (this.pivotHaloMaterial) {
      this.pivotHaloMaterial.sizeAttenuation = !ortho;
      this.pivotHaloMaterial.size = ortho ? 14 : 0.245;
      this.pivotHaloMaterial.needsUpdate = true;
    }
  }

  frameSpace(): void {
    this.autoFit = true;
    this.applyCameraForMode(true);
  }

  private resize(): void {
    if (this.disposed) return;
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    if (this.camera === this.persp) {
      this.persp.aspect = w / h;
      this.persp.updateProjectionMatrix();
      if (this.autoFit) this.applyCameraForMode(false);
    } else {
      const aspect = w / h;
      const half = this.radius * 1.08;
      this.orthoHalfH = Math.max(half, half / aspect);
      this.ortho.left = -this.orthoHalfH * aspect;
      this.ortho.right = this.orthoHalfH * aspect;
      this.ortho.top = this.orthoHalfH;
      this.ortho.bottom = -this.orthoHalfH;
      this.ortho.updateProjectionMatrix();
    }
  }

  // ------------------------------------------------------------------ picking

  private onPointerDown = (ev: PointerEvent): void => {
    if (ev.button !== 0) return;
    this.pointerDown = { x: ev.clientX, y: ev.clientY };
  };

  private onPointerUp = (ev: PointerEvent): void => {
    if (ev.button !== 0 || !this.pointerDown) return;
    const moved = Math.hypot(ev.clientX - this.pointerDown.x, ev.clientY - this.pointerDown.y);
    this.pointerDown = null;
    if (moved > 5 || this.dragging) return;
    if (this.transform.dragging) return;
    // Ignore clicks on the gizmo helper
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    this.raycaster.params.Points = { threshold: this.viewMode === "persp" ? 0.11 : 0.13 };
    const meshes: THREE.Points[] = [];
    for (const e of this.entries.values()) if (e.mesh.visible) meshes.push(e.mesh);
    const hits = this.raycaster.intersectObjects(meshes, false);
    if (hits.length > 0) {
      const pid = (hits[0].object as any).userData.placementId as string;
      this.callbacks.onSelect?.(pid, ev.ctrlKey || ev.metaKey || ev.shiftKey);
    } else {
      this.callbacks.onSelect?.(null, ev.ctrlKey || ev.metaKey || ev.shiftKey);
    }
  };

  // ------------------------------------------------------------------ loop

  private updateLabels(): void {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    const v = new THREE.Vector3();
    for (const [pid, label] of this.labels) {
      const entry = this.entries.get(pid);
      if (!entry || entry.data.visible === false) {
        label.style.display = "none";
        continue;
      }
      if (pid === this.selectedId) {
        v.copy(this.pivot.position);
      } else {
        v.copy(this.roomToWorld(entry.data.position || [0, 0, 0]));
      }
      v.y += 0.12;
      v.project(this.camera);
      if (v.z > 1 || v.z < -1) {
        label.style.display = "none";
        continue;
      }
      const x = (v.x * 0.5 + 0.5) * w;
      const y = (-v.y * 0.5 + 0.5) * h;
      label.style.display = "";
      const lift = pid === this.selectedId ? -270 : this.selectedIds.has(pid) ? -200 : -135;
      label.style.transform = `translate(-50%, ${lift}%) translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
    }
    // Room name labels for multi-room context view
    for (const [sid, lab] of this.roomLabels) {
      if (!this.showAllRooms) {
        lab.style.display = "none";
        continue;
      }
      const ws = this.worldSpaces.find((w) => w.id === sid);
      const poly = ws?.floor_polygon || [];
      if (!ws || !poly.length) {
        lab.style.display = "none";
        continue;
      }
      let cx = 0, cy = 0, cz = 0;
      for (const p of poly) { cx += p[0]; cy += p[1]; cz += p[2]; }
      const center = new THREE.Vector3(cx / poly.length, cy / poly.length + 0.15, cz / poly.length);
      center.project(this.camera);
      if (center.z > 1 || center.z < -1) {
        lab.style.display = "none";
        continue;
      }
      const lx = (center.x * 0.5 + 0.5) * w;
      const ly = (-center.y * 0.5 + 0.5) * h;
      lab.style.display = "";
      lab.style.transform = `translate(-50%, 30%) translate(${lx.toFixed(1)}px, ${ly.toFixed(1)}px)`;
    }
  }

  frameSelection(): void {
    const ids = this.selectedIds.size ? [...this.selectedIds] : [...this.entries.keys()];
    if (!ids.length) {
      this.frameSpace();
      return;
    }
    const box = new THREE.Box3();
    for (const id of ids) {
      const e = this.entries.get(id);
      if (!e) continue;
      for (const p of e.data.points || []) box.expandByPoint(new THREE.Vector3(p[0], p[1], p[2]));
    }
    if (box.isEmpty()) {
      this.frameSpace();
      return;
    }
    const center = box.getCenter(new THREE.Vector3());
    const half = box.getSize(new THREE.Vector3()).length() / 2;
    const r = Math.max(0.35, half);
    this.autoFit = false;
    if (this.viewMode === "persp") {
      const dir = this.persp.position.clone().sub(this.controls.target);
      if (dir.lengthSq() < 1e-6) dir.set(0.66, 0.5, -1.0);
      dir.normalize();
      const vfov = (this.persp.fov * Math.PI) / 180;
      const aspect = Math.max(0.25, this.container.clientWidth / Math.max(1, this.container.clientHeight));
      const hfov = 2 * Math.atan(Math.tan(vfov / 2) * aspect);
      const dist = (r / Math.sin(Math.min(vfov, hfov) / 2)) * 1.35;
      this.controls.target.copy(center);
      this.persp.position.copy(center).addScaledVector(dir, Math.max(dist, 0.8));
      this.controls.update();
    } else {
      this.controls.target.copy(center);
      const aspect = Math.max(0.25, this.container.clientWidth / Math.max(1, this.container.clientHeight));
      this.orthoHalfH = Math.max(r * 1.35, (r * 1.35) / aspect);
      this.ortho.zoom = 1;
      this.ortho.left = -this.orthoHalfH * aspect;
      this.ortho.right = this.orthoHalfH * aspect;
      this.ortho.top = this.orthoHalfH;
      this.ortho.bottom = -this.orthoHalfH;
      const offset = this.ortho.position.clone().sub(this.ortho.up.clone().multiplyScalar(0));
      void offset;
      if (this.viewMode === "top") this.ortho.position.set(center.x, center.y + this.radius * 4, center.z + 0.0001);
      else if (this.viewMode === "front") this.ortho.position.set(center.x, center.y, center.z - this.radius * 4);
      else this.ortho.position.set(center.x + this.radius * 4, center.y, center.z);
      this.ortho.lookAt(center);
      this.ortho.updateProjectionMatrix();
      this.controls.update();
    }
  }

  private animate = (): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.animate);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.updateLabels();
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObs.disconnect();
    this.renderer.domElement.removeEventListener("pointerdown", this.onPointerDown);
    this.renderer.domElement.removeEventListener("pointerup", this.onPointerUp);
    this.transform.detach();
    this.transform.dispose();
    this.controls.dispose();
    this.disposeGroup(this.roomGroup);
    this.disposeGroup(this.contextGroup);
    for (const el of this.roomLabels.values()) el.remove();
    this.roomLabels.clear();
    this.fixturesGroup.clear();
    for (const obj of this.extras) {
      obj.traverse((o: any) => {
        o.geometry?.dispose?.();
        if (Array.isArray(o.material)) o.material.forEach((m: any) => m.dispose?.());
        else o.material?.dispose?.();
      });
    }
    this.extras = [];
    for (const e of this.entries.values()) {
      e.mesh.geometry.dispose();
      e.material.dispose();
      e.haloMaterial.dispose();
    }
    this.entries.clear();
    this.clearPivot();
    this.labelLayer.remove();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
