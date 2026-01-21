from __future__ import annotations

from typing import Optional, Dict, List, Tuple
import math
import numpy as np
import geopandas as gpd
import networkx as nx
import osmnx as ox
from sklearn.neighbors import NearestNeighbors
from shapely.geometry import Polygon, Point, MultiPoint, box, LineString, MultiLineString
from shapely.ops import unary_union, voronoi_diagram, polygonize
from shapely.prepared import prep
from pyproj import CRS, Transformer
from shapely.ops import transform as shp_transform


def _unique_seed_nodes(G: nx.MultiDiGraph, seed_points_gdf: gpd.GeoDataFrame, k_neigh: int = 10, logger=None) -> List[int]:
    """Snap seed points to unique nearest network nodes.

    When many seed points are very close (common after k-means + snapping),
    multiple seeds can collapse onto the same street node. Multi-source
    Dijkstra then effectively treats them as one seed, which can create
    "monster" territories. This helper ensures each seed gets a unique node
    whenever possible.
    """
    if seed_points_gdf is None or seed_points_gdf.empty:
        return []

    node_ids = np.asarray(list(G.nodes()))
    if len(node_ids) == 0:
        return []

    xs = np.asarray([float(G.nodes[n].get("x")) for n in node_ids])
    ys = np.asarray([float(G.nodes[n].get("y")) for n in node_ids])
    coords = np.column_stack([xs, ys])
    q = np.column_stack([
        seed_points_gdf.geometry.x.to_numpy(dtype=float),
        seed_points_gdf.geometry.y.to_numpy(dtype=float),
    ])
    n_neighbors = int(max(1, min(int(k_neigh), len(node_ids))))
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="kd_tree")
    nn.fit(coords)
    _, idx = nn.kneighbors(q)

    used: set[int] = set()
    out: List[int] = []
    collisions = 0
    for row in idx:
        chosen = None
        for ii in row:
            nid = int(node_ids[int(ii)])
            if nid not in used:
                chosen = nid
                break
        if chosen is None:
            collisions += 1
            chosen = int(node_ids[int(row[0])])
        used.add(chosen)
        out.append(chosen)

    if logger is not None and collisions:
        try:
            logger.info(f"Seed node collisions resolved: {collisions}")
        except Exception:
            pass
    return out

# Optional, used for alpha-shape boundary refinement (Phase 6)
try:  # pragma: no cover
    from scipy.spatial import Delaunay  # type: ignore
except Exception:  # pragma: no cover
    Delaunay = None  # type: ignore


def planar_voronoi_polygons(seed_points_gdf: gpd.GeoDataFrame, clip_poly: Polygon) -> gpd.GeoDataFrame:
    """Planar Voronoi (fallback)."""
    if seed_points_gdf is None or seed_points_gdf.empty:
        return gpd.GeoDataFrame({"seed_id": [], "geometry": []}, crs="EPSG:4326")
    seeds = seed_points_gdf.copy()
    mp = unary_union(list(seeds.geometry))
    vd = voronoi_diagram(mp, envelope=clip_poly.buffer(0.05))
    polys: List[dict] = []
    for cell in (vd.geoms if hasattr(vd, "geoms") else [vd]):
        cell_clip = cell.intersection(clip_poly)
        if cell_clip.is_empty:
            continue
        ccent = cell_clip.representative_point()
        # assign to nearest seed
        dmin = None
        sid = None
        for _, r in seeds.iterrows():
            d = ccent.distance(r.geometry)
            if dmin is None or d < dmin:
                dmin = d
                sid = r.get("seed_id")
        if sid is None:
            continue
        polys.append({"seed_id": sid, "geometry": cell_clip})
    gdf = gpd.GeoDataFrame(polys, crs="EPSG:4326")
    # dissolve in case multiple parts per seed
    if len(gdf):
        gdf = gdf.dissolve(by="seed_id", as_index=False)
    return gdf


def _utm_crs_for(lon: float, lat: float) -> CRS:
    zone = int(math.floor((lon + 180) / 6) + 1)
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return CRS.from_epsg(epsg)


def _labeled_multi_source_dijkstra(G: nx.MultiDiGraph, sources: List[Tuple[int, str]], weight: str) -> Dict[int, str]:
    """Return best-label per node under multi-source Dijkstra (single pass)."""
    import heapq
    seen: Dict[int, float] = {}
    label: Dict[int, str] = {}
    h = []
    for node, lab in sources:
        heapq.heappush(h, (0.0, node, lab))
    while h:
        dist, u, lab = heapq.heappop(h)
        if u in seen:
            continue
        seen[u] = dist
        label[u] = lab
        for v, edict in G[u].items():
            best_w = None
            for _, data in edict.items():
                w = data.get(weight)
                if w is None:
                    continue
                try:
                    w = float(w)
                except Exception:
                    continue
                if best_w is None or w < best_w:
                    best_w = w
            if best_w is None:
                continue
            nd = dist + best_w
            if v in seen:
                continue
            heapq.heappush(h, (nd, v, lab))
    return label


def _circumradius(pa: np.ndarray, pb: np.ndarray, pc: np.ndarray) -> float:
    """Circumradius of triangle (a,b,c) in 2D, robust to degeneracy."""
    a = np.linalg.norm(pb - pc)
    b = np.linalg.norm(pa - pc)
    c = np.linalg.norm(pa - pb)
    s = (a + b + c) / 2.0
    # Heron's formula area
    area2 = max(s * (s - a) * (s - b) * (s - c), 0.0)
    if area2 <= 1e-12:
        return float("inf")
    area = math.sqrt(area2)
    return (a * b * c) / max(4.0 * area, 1e-12)


def _alpha_shape_polygon(points_xy: np.ndarray, radius_m: float):
    """Alpha shape (concave hull) using Delaunay triangulation.

    radius_m is a circumradius threshold in meters: triangles with circumradius
    <= radius_m are kept. Larger radius -> more concave detail.
    """
    if points_xy is None or len(points_xy) == 0:
        return None
    if len(points_xy) < 4 or Delaunay is None:
        try:
            return MultiPoint([Point(float(x), float(y)) for x, y in points_xy]).convex_hull
        except Exception:
            return None

    tri = Delaunay(points_xy)
    edges = set()
    for ia, ib, ic in tri.simplices:
        pa = points_xy[ia]
        pb = points_xy[ib]
        pc = points_xy[ic]
        r = _circumradius(pa, pb, pc)
        if r <= float(radius_m):
            edges.add(tuple(sorted((ia, ib))))
            edges.add(tuple(sorted((ib, ic))))
            edges.add(tuple(sorted((ic, ia))))

    if not edges:
        return MultiPoint([Point(float(x), float(y)) for x, y in points_xy]).convex_hull

    lines = []
    for i, j in edges:
        lines.append(LineString([(float(points_xy[i, 0]), float(points_xy[i, 1])), (float(points_xy[j, 0]), float(points_xy[j, 1]))]))
    mls = MultiLineString(lines)
    polys = list(polygonize(mls))
    if not polys:
        return MultiPoint([Point(float(x), float(y)) for x, y in points_xy]).convex_hull
    geom = unary_union(polys)
    try:
        geom = geom.buffer(0)
    except Exception:
        pass
    return geom


def _network_voronoi_graph_hull(
    G: nx.MultiDiGraph,
    seed_points_gdf: gpd.GeoDataFrame,
    clip_poly: Polygon,
    weight: str,
    alpha_radius_m: float,
    node_sample_per_seed: int = 15000,
    logger=None,
) -> gpd.GeoDataFrame:
    """Network Voronoi labeling on the graph; convert labeled nodes to polygons via alpha-shape hulls.

    This reduces grid "stair steps" substantially. Final AOI coverage is still enforced
    by the downstream cleanup pipeline (Mode B).
    """
    cen = clip_poly.representative_point()
    utm = _utm_crs_for(float(cen.x), float(cen.y))
    to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True).transform
    clip_utm = shp_transform(to_utm, clip_poly)

    # Restrict labeling to nodes inside the clip polygon (e.g., proto-region).
    # Without this, seeds can "pull" distant graph components across the AOI,
    # which manifests as monster polygons and cross-AOI explosions.
    prep_clip = prep(clip_utm)
    minx, miny, maxx, maxy = clip_utm.bounds
    keep_nodes = []
    for n, d in G.nodes(data=True):
        try:
            lon = float(d.get("x"))
            lat = float(d.get("y"))
        except Exception:
            continue
        try:
            x_u, y_u = to_utm(lon, lat)
        except Exception:
            continue
        if x_u < minx or x_u > maxx or y_u < miny or y_u > maxy:
            continue
        # covers() keeps boundary nodes, which helps avoid tiny slivers at clip edges
        if prep_clip.covers(Point(x_u, y_u)):
            keep_nodes.append(n)

    G_work = G
    if keep_nodes:
        try:
            G_work = G.subgraph(keep_nodes).copy()
        except Exception:
            G_work = G

    # Snap seeds to nodes
    try:
        seed_nodes = _unique_seed_nodes(G_work, seed_points_gdf, k_neigh=10, logger=logger)
    except Exception as e:
        if logger:
            logger.warn(f"Nearest-nodes for seeds failed; falling back to planar Voronoi. Reason: {e}")
        return planar_voronoi_polygons(seed_points_gdf, clip_poly)

    sources = []
    seed_ids = []
    for node, (_, r) in zip(seed_nodes, seed_points_gdf.iterrows()):
        sid = str(r.get("seed_id"))
        sources.append((int(node), sid))
        seed_ids.append(sid)

    if logger:
        logger.info(
            f"Network Voronoi (graph-hull) labeling: seeds={len(sources)} nodes={len(G_work)} weight={weight}"
        )

    # IMPORTANT: treat graph as undirected for territory partitioning (see comment in grid path).
    try:
        G_label = G_work.to_undirected()
    except Exception:
        G_label = G_work
    node_to_seed = _labeled_multi_source_dijkstra(G_label, sources, weight=weight)

    # Node coords (UTM)
    node_items = list(G_work.nodes(data=True))
    node_ids = np.array([int(n) for n, _ in node_items], dtype=np.int64)
    lons = np.array([float(d.get("x")) for _, d in node_items], dtype=float)
    lats = np.array([float(d.get("y")) for _, d in node_items], dtype=float)

    tf = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    xs, ys = tf.transform(lons, lats)
    pts_xy = np.column_stack([xs, ys])

    # Seed xy (for euclid fallback labels)
    seeds_utm = gpd.GeoSeries(seed_points_gdf.geometry, crs="EPSG:4326").to_crs(utm)
    seed_xy = np.column_stack([seeds_utm.x.to_numpy(), seeds_utm.y.to_numpy()])
    seed_ids = seed_points_gdf["seed_id"].astype(str).to_list()

    def euclid_seed_id(xy: np.ndarray) -> str:
        d = np.sum((seed_xy - xy) ** 2, axis=1)
        return seed_ids[int(np.argmin(d))]

    # Build per-seed point lists
    per_seed: Dict[str, List[np.ndarray]] = {sid: [] for sid in seed_ids}
    for nid, xy in zip(node_ids, pts_xy):
        sid = node_to_seed.get(int(nid))
        if sid is None:
            sid = euclid_seed_id(xy)
        per_seed.setdefault(str(sid), []).append(xy)

    # Build polygons per seed
    rows = []
    for sid, pts in per_seed.items():
        if not pts:
            continue
        arr = np.vstack(pts).astype(float)
        # sample for performance
        if len(arr) > node_sample_per_seed:
            idx = np.random.RandomState(42).choice(len(arr), size=node_sample_per_seed, replace=False)
            arr = arr[idx]

        geom = _alpha_shape_polygon(arr, radius_m=float(alpha_radius_m))
        if geom is None or geom.is_empty:
            try:
                geom = MultiPoint([Point(float(x), float(y)) for x, y in arr]).convex_hull
            except Exception:
                continue

        # Clip to AOI
        try:
            geom = geom.intersection(clip_utm)
        except Exception:
            pass
        if geom is None or geom.is_empty:
            continue
        rows.append({"seed_id": str(sid), "geometry": geom})

    if not rows:
        return planar_voronoi_polygons(seed_points_gdf, clip_poly)

    gdf = gpd.GeoDataFrame(rows, crs=utm)
    # Dissolve in case multiple parts (alpha may create multipolygons)
    gdf = gdf.dissolve(by="seed_id", as_index=False)
    try:
        gdf["geometry"] = gdf["geometry"].buffer(0)
    except Exception:
        pass

    # Ensure full AOI coverage: assign any leftover AOI pieces to the nearest territory.
    try:
        union = gdf.unary_union
        leftover = clip_utm.difference(union)
        if leftover is not None and not leftover.is_empty:
            # Representative points for distance assignment
            reps = gdf.geometry.apply(lambda g: g.representative_point() if g is not None else None)
            parts = list(leftover.geoms) if hasattr(leftover, "geoms") else [leftover]
            for part in parts:
                if part is None or part.is_empty:
                    continue
                rp = part.representative_point()
                dists = reps.apply(lambda r: r.distance(rp) if r is not None else float("inf"))
                idx = int(dists.idxmin())
                gdf.at[idx, "geometry"] = gdf.at[idx, "geometry"].union(part)
    except Exception:
        pass

    # Optional cleanup: move only *small* disconnected islands to a neighbor.
    #
    # IMPORTANT: Do not aggressively merge large disconnected components into a single neighbor,
    # as that can create "monster polygons" (one territory absorbing many big islands).
    # Large components are kept with their original territory so downstream balancing can split them.
    try:
        ISLAND_MAX_ABS_M2 = 250_000.0  # 0.25 km^2
        ISLAND_MAX_REL = 0.05  # 5% of the main component area

        for i in list(gdf.index):
            geom = gdf.at[i, "geometry"]
            if geom is None or geom.is_empty:
                continue
            if geom.geom_type == "Polygon":
                continue

            # Extract polygon components
            polys = []
            if geom.geom_type == "MultiPolygon":
                polys = list(geom.geoms)
            else:
                # GeometryCollection etc: keep polygonal components only
                try:
                    polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
                    flat = []
                    for g in polys:
                        if g.geom_type == "Polygon":
                            flat.append(g)
                        elif g.geom_type == "MultiPolygon":
                            flat.extend(list(g.geoms))
                    polys = flat
                except Exception:
                    polys = []

            polys = [p for p in polys if p is not None and not p.is_empty]
            if len(polys) <= 1:
                continue

            polys.sort(key=lambda p: p.area, reverse=True)
            main = polys[0]
            extras = polys[1:]

            keep_with_main = [main]
            # Recompute representative points each iteration because geometries may change.
            reps = gdf.geometry.apply(lambda g: g.representative_point() if g is not None else None)

            for part in extras:
                # Decide whether this is a tiny island (safe to reassign) or a substantial component.
                is_small = (part.area <= ISLAND_MAX_ABS_M2) or (part.area <= ISLAND_MAX_REL * main.area)
                if not is_small:
                    keep_with_main.append(part)
                    continue

                rp = part.representative_point()
                dists = reps.apply(lambda r: r.distance(rp) if r is not None else float("inf"))
                dists.loc[i] = float("inf")
                j = int(dists.idxmin())
                gdf.at[j, "geometry"] = gdf.at[j, "geometry"].union(part)

            # Keep the main + any large components together (may remain MultiPolygon).
            try:
                gdf.at[i, "geometry"] = unary_union(keep_with_main)
            except Exception:
                gdf.at[i, "geometry"] = main

        gdf["geometry"] = gdf["geometry"].buffer(0)
    except Exception:
        pass

    # Back to WGS84
    return gdf.set_crs(utm).to_crs("EPSG:4326")


def network_voronoi_polygons(
    G: nx.MultiDiGraph,
    seed_points_gdf: gpd.GeoDataFrame,
    clip_poly: Polygon,
    weight: str = "travel_time",
    grid_resolution_m: float = 150.0,
    method: str = "grid",
    alpha_radius_m: float = 600.0,
    logger=None,
) -> gpd.GeoDataFrame:
    """Network-based Voronoi territories.

    Phase 6 adds a boundary refinement option:
      - method='grid' (previous behavior): label a grid and tile with squares (guaranteed coverage, can look stair-stepped)
      - method='graph_hull': label graph nodes, then convert to polygons via alpha-shape hulls (smoother), with downstream
        cleanup enforcing full AOI coverage / no overlaps / no gaps.
    """
    if seed_points_gdf is None or seed_points_gdf.empty:
        return gpd.GeoDataFrame({"seed_id": [], "geometry": []}, crs="EPSG:4326")

    method_norm = (method or "grid").strip().lower()
    if method_norm in ("graph", "graph_hull", "hull", "alpha", "alpha_hull"):
        if Delaunay is None:
            if logger:
                logger.warn("Graph-hull boundary method requested, but SciPy is missing; falling back to grid.")
            method_norm = "grid"
        else:
            return _network_voronoi_graph_hull(
                G=G,
                seed_points_gdf=seed_points_gdf,
                clip_poly=clip_poly,
                weight=weight,
                alpha_radius_m=float(alpha_radius_m),
                logger=logger,
            )

    # ----------------- legacy grid rasterization -----------------
    cen = clip_poly.representative_point()
    utm = _utm_crs_for(float(cen.x), float(cen.y))
    to_utm = Transformer.from_crs("EPSG:4326", utm, always_xy=True).transform
    to_wgs = Transformer.from_crs(utm, "EPSG:4326", always_xy=True).transform
    clip_utm = shp_transform(to_utm, clip_poly)

    # Prepare seeds (snap to nearest nodes)
    try:
        seed_nodes = _unique_seed_nodes(G, seed_points_gdf, k_neigh=10, logger=logger)
    except Exception as e:
        if logger:
            logger.warn(f"Nearest-nodes for seeds failed; falling back to planar Voronoi. Reason: {e}")
        return planar_voronoi_polygons(seed_points_gdf, clip_poly)

    sources = []
    for node, (_, r) in zip(seed_nodes, seed_points_gdf.iterrows()):
        sources.append((int(node), str(r.get("seed_id"))))

    if logger:
        logger.info(f"Network Voronoi (grid) labeling: seeds={len(sources)} nodes={len(G)} weight={weight}")

    # IMPORTANT: treat the street graph as undirected for territory partitioning.
    # Using a directed MultiDiGraph can leave many nodes unreachable from a source (one-ways),
    # which triggers the Euclidean fallback and produces "islands" and occasional monster polygons.
    try:
        G_label = G.to_undirected()
    except Exception:
        G_label = G

    node_to_seed = _labeled_multi_source_dijkstra(G_label, sources, weight=weight)

    # Build grid points within AOI (in UTM)
    minx, miny, maxx, maxy = clip_utm.bounds
    res = float(grid_resolution_m)
    xs = np.arange(minx, maxx + res, res)
    ys = np.arange(miny, maxy + res, res)

    grid_pts_utm: List[Point] = []
    for y in ys:
        for x in xs:
            p = Point(float(x), float(y))
            if clip_utm.contains(p):
                grid_pts_utm.append(p)

    if not grid_pts_utm:
        return planar_voronoi_polygons(seed_points_gdf, clip_poly)

    # Convert grid to WGS84 for nearest nodes
    lons, lats = zip(*[to_wgs(p.x, p.y) for p in grid_pts_utm])
    try:
        # nearest_nodes works on both directed and undirected graphs; use the labeling graph for consistency.
        grid_nodes = ox.distance.nearest_nodes(G_label, X=np.array(lons), Y=np.array(lats))
    except Exception as e:
        if logger:
            logger.warn(f"Nearest-nodes for grid failed; falling back to planar Voronoi. Reason: {e}")
        return planar_voronoi_polygons(seed_points_gdf, clip_poly)

    # Euclidean fallback for disconnected nodes
    seeds_utm = gpd.GeoSeries(seed_points_gdf.geometry, crs="EPSG:4326").to_crs(utm)
    seed_xy = np.column_stack([seeds_utm.x.to_numpy(), seeds_utm.y.to_numpy()])
    seed_ids = seed_points_gdf["seed_id"].astype(str).to_list()

    def euclid_label(pt: Point) -> str:
        arr = np.array([pt.x, pt.y])
        d = np.sum((seed_xy - arr) ** 2, axis=1)
        return seed_ids[int(np.argmin(d))]

    labels: List[str] = []
    for p, n in zip(grid_pts_utm, grid_nodes):
        lab = node_to_seed.get(int(n))
        if lab is None:
            lab = euclid_label(p)
        labels.append(lab)

    # Build polygons by tiling the AOI with square cells (one label per cell), then dissolving per label.
    half = res / 2.0
    cells = []
    for p, lab in zip(grid_pts_utm, labels):
        cell = box(p.x - half, p.y - half, p.x + half, p.y + half).intersection(clip_utm)
        if cell.is_empty:
            continue
        cells.append({"seed_id": lab, "geometry": cell})

    if not cells:
        return planar_voronoi_polygons(seed_points_gdf, clip_poly)

    gdf = gpd.GeoDataFrame(cells, crs=utm).dissolve(by="seed_id", as_index=False)
    try:
        gdf["geometry"] = gdf["geometry"].buffer(0)
    except Exception:
        pass

    # Fill gaps to fully cover AOI
    union = unary_union(list(gdf.geometry))
    leftover = clip_utm.difference(union)
    if not leftover.is_empty:
        parts = list(leftover.geoms) if hasattr(leftover, "geoms") else [leftover]
        for part in parts:
            if part.is_empty:
                continue
            c = part.representative_point()
            best = None
            best_id = None
            for _, r in gdf.iterrows():
                d = c.distance(r.geometry.representative_point())
                if best is None or d < best:
                    best = d
                    best_id = r["seed_id"]
            if best_id is not None:
                gdf.loc[gdf["seed_id"] == best_id, "geometry"] = gdf.loc[gdf["seed_id"] == best_id, "geometry"].iloc[0].union(part)

    try:
        gdf["geometry"] = gdf["geometry"].buffer(0)
    except Exception:
        pass

    # Ensure full AOI coverage: assign any leftover AOI pieces to the nearest territory.
    try:
        union = gdf.unary_union
        leftover = clip_utm.difference(union)
        if leftover is not None and not leftover.is_empty:
            # Representative points for distance assignment
            reps = gdf.geometry.apply(lambda g: g.representative_point() if g is not None else None)
            parts = list(leftover.geoms) if hasattr(leftover, "geoms") else [leftover]
            for part in parts:
                if part is None or part.is_empty:
                    continue
                rp = part.representative_point()
                dists = reps.apply(lambda r: r.distance(rp) if r is not None else float("inf"))
                idx = int(dists.idxmin())
                gdf.at[idx, "geometry"] = gdf.at[idx, "geometry"].union(part)
    except Exception:
        pass

    # Enforce *mostly* single-part polygons per territory.
    # IMPORTANT: aggressively reassigning ALL disconnected components can create a "monster" polygon
    # (one territory absorbs many large islands). We only reassign *small* islands; large components
    # stay attached to their original territory and are expected to be handled by later balancing.
    try:
        ISLAND_MAX_ABS_M2 = 250_000.0  # 0.25 km^2
        ISLAND_MAX_REL = 0.05          # 5% of the main part

        for i in list(gdf.index):
            geom = gdf.at[i, "geometry"]
            if geom is None or geom.is_empty or geom.geom_type != "MultiPolygon":
                continue

            polys = [p for p in geom.geoms if p is not None and not p.is_empty]
            if len(polys) <= 1:
                continue
            polys.sort(key=lambda p: p.area, reverse=True)
            main = polys[0]
            extras = polys[1:]

            keep = [main]
            # recompute representative points each iteration because geometries can change
            reps = gdf.geometry.apply(lambda g: g.representative_point() if g is not None else None)

            for part in extras:
                if part is None or part.is_empty:
                    continue
                # Only reassign *small* islands.
                if (part.area <= ISLAND_MAX_ABS_M2) or (part.area <= ISLAND_MAX_REL * main.area):
                    rp = part.representative_point()
                    dists = reps.apply(lambda r: r.distance(rp) if r is not None else float("inf"))
                    dists.loc[i] = float("inf")
                    j = int(dists.idxmin())
                    gdf.at[j, "geometry"] = gdf.at[j, "geometry"].union(part)
                    # update reps for subsequent island assignments
                    reps = gdf.geometry.apply(lambda g: g.representative_point() if g is not None else None)
                else:
                    keep.append(part)

            # keep large components with their original territory
            try:
                from shapely.ops import unary_union
                gdf.at[i, "geometry"] = unary_union(keep)
            except Exception:
                # fallback: keep as MultiPolygon
                gdf.at[i, "geometry"] = geom

        gdf["geometry"] = gdf["geometry"].buffer(0)
    except Exception:
        pass

    # Back to WGS84
    return gdf.set_crs(utm).to_crs("EPSG:4326")


def add_colors(polys: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if polys is None or polys.empty:
        return polys
    out = polys.copy()
    colors = []
    for i in range(len(out)):
        h = (i * 47) % 360
        colors.append(f"hsl({h},70%,45%)")
    out["color"] = colors
    return out
