// Pure room-space helpers shared by the Spaces editor views.
// Coordinates are right-handed meters in ROOM space: +X right, +Y up, +Z front→back.

export type Vec3 = [number, number, number];

export interface RoomLike {
  width?: number;
  height?: number;
  depth?: number;
  shape?: string;
  footprint?: number[][];
}

export function roomDims(space: RoomLike | null | undefined): Vec3 {
  return [Number(space?.width) || 5, Number(space?.height) || 3, Number(space?.depth) || 4];
}

export function footprintOf(space: RoomLike | null | undefined): number[][] | null {
  if (space?.shape === "polygon" && Array.isArray(space.footprint) && space.footprint.length >= 3) return space.footprint;
  return null;
}

export function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

export function pointInFootprint(x: number, z: number, fp: number[][]): boolean {
  let inside = false;
  for (let i = 0, j = fp.length - 1; i < fp.length; j = i++) {
    const [xi, zi] = fp[i];
    const [xj, zj] = fp[j];
    if (zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi) inside = !inside;
  }
  return inside;
}

/** Nearest point on the footprint outline to (x, z). */
export function nearestOnFootprint(x: number, z: number, fp: number[][]): { x: number; z: number; dist: number } {
  let best = { x: fp[0][0], z: fp[0][1], dist: Infinity };
  for (let i = 0; i < fp.length; i++) {
    const [ax, az] = fp[i];
    const [bx, bz] = fp[(i + 1) % fp.length];
    const dx = bx - ax;
    const dz = bz - az;
    const len2 = dx * dx + dz * dz;
    const t = len2 > 1e-12 ? Math.max(0, Math.min(1, ((x - ax) * dx + (z - az) * dz) / len2)) : 0;
    const px = ax + dx * t;
    const pz = az + dz * t;
    const dist = Math.hypot(x - px, z - pz);
    if (dist < best.dist) best = { x: px, z: pz, dist };
  }
  return best;
}

/** Room centre (area centroid for polygon footprints, bounding-box centre otherwise). */
export function roomCenter(space: RoomLike | null | undefined): Vec3 {
  const [w, h, d] = roomDims(space);
  const fp = footprintOf(space);
  if (fp) {
    let a2 = 0;
    let cx = 0;
    let cz = 0;
    for (let i = 0; i < fp.length; i++) {
      const [x1, z1] = fp[i];
      const [x2, z2] = fp[(i + 1) % fp.length];
      const cr = x1 * z2 - x2 * z1;
      a2 += cr;
      cx += (x1 + x2) * cr;
      cz += (z1 + z2) * cr;
    }
    if (Math.abs(a2) > 1e-9) return [cx / (3 * a2), h / 2, cz / (3 * a2)];
  }
  return [w / 2, h / 2, d / 2];
}

export interface SurfaceSnapResult {
  position: Vec3;
  surfaces: string[];
}

/**
 * Snap a room-space point to room surfaces (floor, ceiling, walls). With a finite
 * `tol` every axis within tolerance snaps independently (so corners/edges work);
 * with `tol = Infinity` only the single nearest surface is used.
 * Polygon rooms use the footprint outline for walls.
 */
export function snapToSurfaces(p: number[], space: RoomLike | null | undefined, tol = 0.2): SurfaceSnapResult {
  const [w, h, d] = roomDims(space);
  const fp = footprintOf(space);
  const [x, y, z] = [Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0];
  interface Cand {
    dist: number;
    axes: string;
    label: string;
    apply: (o: Vec3) => void;
  }
  const cands: Cand[] = [
    { dist: Math.abs(y), axes: "y", label: "floor", apply: (o) => (o[1] = 0) },
    { dist: Math.abs(y - h), axes: "y", label: "ceiling", apply: (o) => (o[1] = h) },
  ];
  if (fp) {
    const n = nearestOnFootprint(x, z, fp);
    cands.push({ dist: n.dist, axes: "xz", label: "wall", apply: (o) => { o[0] = n.x; o[2] = n.z; } });
  } else {
    cands.push(
      { dist: Math.abs(x), axes: "x", label: "wall −X", apply: (o) => (o[0] = 0) },
      { dist: Math.abs(x - w), axes: "x", label: "wall +X", apply: (o) => (o[0] = w) },
      { dist: Math.abs(z), axes: "z", label: "wall −Z", apply: (o) => (o[2] = 0) },
      { dist: Math.abs(z - d), axes: "z", label: "wall +Z", apply: (o) => (o[2] = d) },
    );
  }
  cands.sort((a, b) => a.dist - b.dist);
  const out: Vec3 = [x, y, z];
  const used = new Set<string>();
  const surfaces: string[] = [];
  for (const c of cands) {
    if (Number.isFinite(tol)) {
      if (c.dist > tol) break;
    } else if (surfaces.length) {
      break;
    }
    if ([...c.axes].some((a) => used.has(a))) continue;
    c.apply(out);
    for (const a of c.axes) used.add(a);
    surfaces.push(c.label);
  }
  return { position: [round3(out[0]), round3(out[1]), round3(out[2])], surfaces };
}

export interface FloorPoint {
  x: number;
  z: number;
  valid: boolean;
}

/**
 * Constrain a floor-plane point to the room. Box rooms clamp (invalid if more than
 * 1 m outside); polygon rooms are valid only inside the footprint.
 */
export function constrainToFloor(x: number, z: number, space: RoomLike | null | undefined, grid: number, snap: boolean): FloorPoint {
  const [w, , d] = roomDims(space);
  const fp = footprintOf(space);
  const snapV = (v: number) => (snap && grid > 0 ? Math.round(v / grid) * grid : v);
  if (fp) {
    if (snap) {
      const sx = snapV(x);
      const sz = snapV(z);
      if (pointInFootprint(sx, sz, fp)) return { x: round3(sx), z: round3(sz), valid: true };
    }
    return { x: round3(x), z: round3(z), valid: pointInFootprint(x, z, fp) };
  }
  const out = x < -1 || x > w + 1 || z < -1 || z > d + 1;
  const cx = Math.max(0, Math.min(w, snapV(x)));
  const cz = Math.max(0, Math.min(d, snapV(z)));
  return { x: round3(cx), z: round3(cz), valid: !out };
}

/** Yaw (degrees, rotation.y) so a fixture's local +Z axis points from `from` towards `to` (room XZ). */
export function yawToward(from: number[], to: number[]): number {
  const dx = (to[0] || 0) - (from[0] || 0);
  const dz = (to[2] || 0) - (from[2] || 0);
  if (Math.hypot(dx, dz) < 1e-6) return 0;
  return round3((Math.atan2(dx, dz) * 180) / Math.PI);
}
