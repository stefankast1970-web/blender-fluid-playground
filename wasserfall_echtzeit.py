"""Eigener Echtzeit-Wasserfall fuer Blender 4.5+ (kein Fluid-Modifier).

In Blender: Scripting > dieses Skript oeffnen > Alt+P.
Bedienung: 3D-Ansicht > N > Wasserfall. Laeuft ohne Timeline/Backen.

Modell: ballistische Tropfen + lineare 2D-Wellengleichung. Die fallende
Wasserschicht ist eine animierte Visualisierung des ballistischen Stroms.
Kein vollstaendiger Volumen-, Druck- oder Luftsolver; Zufluss/Abfluss implizit.
Film-Aufrisse sind eine mitbewegte visuelle Regel, keine berechnete Instabilitaet.
"""

import math
import os
import sys
import time
import numpy as np

try:
    import bpy
    from bpy.props import FloatProperty, PointerProperty
    from mathutils import Vector
except ImportError:
    bpy = None  # Der numerische Kern laesst sich auch ohne Blender pruefen.

KEY = "echtzeit_wasserfall_runtime"
GRID = 97
DT = 1.0 / 120.0
SURFACE = 0.12
XMIN, XMAX, YMIN, YMAX = -2.65, 2.65, -2.72, 1.60
SOURCE_Z, SOURCE_Y, FLOW_SPEED = 4.23, 0.62, 0.78
CHANNEL_HALF_WIDTH = 1.06
FALL_COUNT, SPLASH_COUNT = 460, 420
SHRED_COUNT = 240
STREAM_COLS, SOURCE_ROWS, FALL_ROWS = 65, 39, 113
STREAM_ROWS = SOURCE_ROWS + FALL_ROWS - 1
FALL_TIME = math.sqrt(2*(SOURCE_Z-SURFACE)/9.81)
DROP_DISPLAY_SCALE = .45  # Nur die sichtbare Groesse; keine Aenderung der Flugbahnen.


class WaterModel:
    """Physik unabhaengig von Blender; alle Laengen in Metern."""

    def __init__(self, seed=18):
        self.rng = np.random.default_rng(seed)
        # Separater Zufallsgenerator: weiches, mitstroemendes Hoehenfeld fuer
        # den Zufluss. Kein synchrones Sinusmuster ueber die ganze Breite.
        self.flow_noise = np.random.default_rng(seed + 317).uniform(-1, 1, (127,127))
        self.t = 0.0
        self.x, self.y = np.meshgrid(
            np.linspace(XMIN, XMAX, GRID, dtype=np.float32),
            np.linspace(YMIN, YMAX, GRID, dtype=np.float32))
        self.h = np.zeros_like(self.x)
        self.v = np.zeros_like(self.h)
        self.dx = (XMAX - XMIN) / (GRID - 1)
        self.dy = (YMAX - YMIN) / (GRID - 1)
        self.fall = np.empty((FALL_COUNT, 3), dtype=np.float32)
        self.fall_v = np.zeros_like(self.fall)
        self.fall_r = self.rng.uniform(0.012, 0.032, FALL_COUNT).astype(np.float32)
        self.reset_falling(np.arange(FALL_COUNT))
        # Von Beginn an ein gefuellter Wasserstrom statt einer leeren Szene.
        age = self.rng.uniform(0, math.sqrt(2 * (SOURCE_Z - SURFACE) / 9.81), FALL_COUNT)
        self.fall[:, 1] += self.fall_v[:, 1] * age
        self.fall[:, 2] -= 0.5 * 9.81 * age**2
        self.fall_v[:, 2] = -9.81 * age
        self.splash = np.zeros((SPLASH_COUNT, 3), dtype=np.float32)
        self.splash[:, 2] = -2.0
        self.splash_v = np.zeros_like(self.splash)
        self.life = np.zeros(SPLASH_COUNT, dtype=np.float32)
        self.splash_r = self.rng.uniform(0.013, 0.035, SPLASH_COUNT).astype(np.float32)
        self.next_splash = 0
        self.breakup_strength = 1.0
        self.break_rng = np.random.default_rng(seed+911)
        self.shred = np.zeros((SHRED_COUNT,3),dtype=np.float32)
        self.shred[:,2] = -2.0
        self.shred_v = np.zeros_like(self.shred)
        self.shred_life = np.zeros(SHRED_COUNT,dtype=np.float32)
        self.shred_r = self.break_rng.uniform(.004,.012,SHRED_COUNT).astype(np.float32)
        self.next_shred = 0
        self.shred_clock = 0.0

    def flow_sample(self, x, y):
        """Stetiges 2D-Zufallsfeld mit weicher Interpolation."""
        ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x-ix, y-iy
        fx, fy = fx*fx*(3-2*fx), fy*fy*(3-2*fy)
        table = self.flow_noise
        a = table[iy%127, ix%127]*(1-fx) + table[iy%127, (ix+1)%127]*fx
        b = table[(iy+1)%127, ix%127]*(1-fx) + table[(iy+1)%127, (ix+1)%127]*fx
        return a*(1-fy) + b*fy

    def source_offset(self, x, y, t):
        """Unregelmaessige Strukturen werden zur Kante transportiert.

        Anschauliche Oberflaechennaeherung, keine CFD-Turbulenzberechnung.
        Derselbe Wert zum Austrittszeitpunkt laeuft im Wasserfall weiter.
        """
        x, y = np.asarray(x), np.asarray(y) + FLOW_SPEED*np.asarray(t)
        wx = x + .19*self.flow_sample(x*.8+3, y*.8-2)
        wy = y + .14*self.flow_sample(x*.8-8, y*.8+5)
        return (.055*self.flow_sample(wx*1.8, wy*1.8)
                + .022*self.flow_sample(wx*4.3+24, wy*4.3-7)
                + .007*self.flow_sample(wx*6.5-12, wy*6.5+13))

    def reset_falling(self, ids):
        n = len(ids)
        self.fall[ids, 0] = self.rng.uniform(-1.03, 1.03, n)
        self.fall[ids, 1] = SOURCE_Y + self.rng.uniform(-0.045, 0.045, n)
        self.fall[ids, 2] = SOURCE_Z + self.rng.uniform(-0.02, 0.02, n)
        local_flow = self.source_offset(self.fall[ids,0], SOURCE_Y, self.t)
        self.fall[ids, 2] += local_flow
        self.fall_v[ids, 0] = self.rng.uniform(-0.11, 0.11, n)
        self.fall_v[ids, 1] = -FLOW_SPEED + self.rng.uniform(-0.12, 0.12, n)
        self.fall_v[ids, 1] *= 1 + 2.5*local_flow
        self.fall_v[ids, 2] = 0.0

    def tear_margin(self, u, age, t):
        """Visuelle Aufrissregel im mitfallenden Materialkoordinatensystem.

        t-age bezeichnet den Austrittszeitpunkt: dieselben Oeffnungen wandern
        nach unten. Die Schwelle steigt mit dem Fallalter, also wachsen sie.
        Diese Regel ersetzt keine Druck- oder Oberflaechenspannungsberechnung.
        """
        phase = np.asarray(t)-np.asarray(age)
        warp = .16*self.flow_sample(np.asarray(u)*.9+7,phase*.65-4)
        field = (.75*self.flow_sample((np.asarray(u)+warp)*4.6,phase*5.2)
                 + .25*self.flow_sample(np.asarray(u)*10+12,phase*9.3-7))
        gate = np.clip((np.asarray(age)-.22)/.63,0,1)
        gate = gate*gate*(3-2*gate)
        threshold = -.88+self.breakup_strength*gate
        return field-threshold

    def stream_position(self, u, age, t):
        """Gemeinsame Bahn fuer Wasserfilm und sich abloesende Tropfen."""
        u,age = np.asarray(u),np.asarray(age)
        phase = t-age
        width = CHANNEL_HALF_WIDTH*(1+.05*age**2)
        xx = u*width+.010*np.sin(23*u+18*phase)*age**2
        launch_h = self.source_offset(u*CHANNEL_HALF_WIDTH,SOURCE_Y,phase)
        yy = SOURCE_Y-FLOW_SPEED*age+.012*np.sin(32*u+21*phase)*age**2
        zz = SOURCE_Z-.5*9.81*age**2+launch_h*(1-(age/FALL_TIME)**4)
        return np.stack((xx,yy,zz),axis=-1)

    def step_breakup(self, dt):
        alive = self.shred_life > 0
        self.shred_v[alive,2] -= 9.81*dt
        self.shred[alive] += self.shred_v[alive]*dt
        self.shred_life[alive] -= dt
        dead = (self.shred[:,2] <= SURFACE) | (self.shred_life <= 0)
        self.shred_life[dead] = 0
        self.shred[dead,2] = -2.0
        self.shred_clock += dt
        while self.shred_clock >= .04:
            self.shred_clock -= .04
            if self.breakup_strength <= .001:
                continue
            # Kandidaten werden an derselben Aufrissgrenze wie das Mesh gesucht.
            u = self.break_rng.uniform(-.97,.97,48)
            age = self.break_rng.uniform(.35,.89,48)
            margin = self.tear_margin(u,age,self.t)
            chosen = np.flatnonzero(np.abs(margin) < .085)[:6]
            n = len(chosen)
            if not n:
                continue
            u,age = u[chosen],age[chosen]
            ids = (np.arange(n)+self.next_shred)%SHRED_COUNT
            self.next_shred = (self.next_shred+n)%SHRED_COUNT
            self.shred[ids] = self.stream_position(u,age,self.t)
            slope = self.tear_margin(u+.01,age,self.t)-self.tear_margin(u-.01,age,self.t)
            self.shred_v[ids,0] = np.sign(slope)*self.break_rng.uniform(.1,.45,n)
            self.shred_v[ids,1] = -FLOW_SPEED+self.break_rng.uniform(-.15,.15,n)
            self.shred_v[ids,2] = -9.81*age+self.break_rng.uniform(-.15,.15,n)
            self.shred_life[ids] = .8

    def kick(self, x, y, strength=-0.7, radius=0.16):
        """Lokaler Impuls auf die Aenderungsrate der Wasserhoehe."""
        self.v += strength * np.exp(-((self.x-x)**2 + (self.y-y)**2) / (2*radius**2))
        self.v -= self.v.mean()  # Mittlere Wasserhoehe bleibt konstant.

    def spawn_splashes(self, hits):
        n = len(hits)
        if not n:
            return
        ids = (np.arange(n) + self.next_splash) % SPLASH_COUNT
        self.next_splash = (self.next_splash + n) % SPLASH_COUNT
        self.splash[ids] = hits
        self.splash[ids, 2] = SURFACE + 0.025
        angle = self.rng.uniform(0, 2*math.pi, n)
        speed = self.rng.uniform(0.35, 1.65, n)
        self.splash_v[ids, 0] = np.cos(angle) * speed
        self.splash_v[ids, 1] = np.sin(angle) * speed
        self.splash_v[ids, 2] = self.rng.uniform(0.9, 3.25, n)
        self.life[ids] = 1.0

    def step(self, dt=DT, wave_speed=1.6, damping=0.75):
        # Explizite Wellengleichung: h_tt = c*c*Laplace(h) - damping*h_t.
        if wave_speed * dt * math.sqrt(1/self.dx**2 + 1/self.dy**2) >= 1:
            raise ValueError("Zeitschritt zu gross fuer die Wellengleichung")
        self.t += dt
        # Gepolsterter Rand: kein Fluss ueber den Rand, Wellen reflektieren.
        pad = np.pad(self.h, 1, mode="edge")
        lap = ((pad[1:-1, 2:] + pad[1:-1, :-2] - 2*self.h) / self.dx**2
               + (pad[2:, 1:-1] + pad[:-2, 1:-1] - 2*self.h) / self.dy**2)
        self.v += wave_speed**2 * lap * dt
        self.v *= math.exp(-damping * dt)
        self.h += self.v * dt
        self.h -= self.h.mean()

        # Eigene ballistische Integration: erst Geschwindigkeit, dann Position.
        self.fall_v[:, 2] -= 9.81 * dt
        self.fall += self.fall_v * dt
        impact = np.flatnonzero(self.fall[:, 2] <= SURFACE)
        if len(impact):
            hits = self.fall[impact].copy()
            self.spawn_splashes(hits)
            # Aufprall uebertraegt einen kleinen Impuls auf das Wellengitter.
            for hit in hits:
                self.kick(float(hit[0]), float(hit[1]), -0.035, 0.10)
            self.reset_falling(impact)

        alive = self.life > 0
        self.splash_v[alive, 2] -= 9.81 * dt
        self.splash[alive] += self.splash_v[alive] * dt
        self.life[alive] -= dt
        dead = ((self.splash[:, 2] <= SURFACE) & (self.splash_v[:, 2] < 0))
        dead |= (np.abs(self.splash[:, 0]) > XMAX) | (self.splash[:, 1] < YMIN)
        dead |= self.splash[:, 1] > YMAX
        self.life[dead] = 0
        self.splash[self.life <= 0, 2] = -2.0
        self.step_breakup(dt)


def material(name, color, roughness=0.5, metallic=0.0, transmission=0.0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (*color, 1)
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['Transmission Weight'].default_value = transmission
    bsdf.inputs['IOR'].default_value = 1.333 if transmission else 1.45
    return mat


def clear_water_glass(mat):
    """Klares Wasser: Glass statt rein reflektierendem Glossy.

    Ein bereits vorhandener Glass-Shader behaelt seine Einstellungen.
    Vorige Shader bleiben als unverbundene Knoten erhalten.
    """
    nodes,links = mat.node_tree.nodes,mat.node_tree.links
    output = next(n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
    shader = output.inputs['Surface'].links[0].from_node if output.inputs['Surface'].is_linked else None
    if shader is None or shader.type != 'BSDF_GLASS':
        glass = nodes.new('ShaderNodeBsdfGlass')
        glass.name = 'WF_Klares_Wasser_Glass'
        glass.label = 'Klares Wasser - IOR 1.333'
        glass.inputs['Color'].default_value = (1,1,1,1)
        glass.inputs['IOR'].default_value = 1.333
        glass.inputs['Roughness'].default_value = .03
        links.new(glass.outputs['BSDF'],output.inputs['Surface'])
    if not mat.get('wf_glass_refraction_ready'):
        if hasattr(mat,'use_raytrace_refraction'):
            mat.use_raytrace_refraction = True
        if hasattr(mat,'thickness_mode'):
            mat.thickness_mode = 'SLAB'
        mat['wf_glass_refraction_ready'] = True


def mesh_object(scene, name, verts, faces, mat=None, smooth=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    if mat:
        mesh.materials.append(mat)
    if smooth:
        for polygon in mesh.polygons:
            polygon.use_smooth = True
    return obj


def block(scene, name, center, size, mat, bevel=0.06):
    corners = [(-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,1,-1),
               (-1,-1,1), (1,-1,1), (1,1,1), (-1,1,1)]
    verts = [tuple(center[k] + p[k]*size[k]/2 for k in range(3)) for p in corners]
    obj = mesh_object(scene, name, verts,
        [(0,3,2,1), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7)], mat)
    if bevel:
        mod = obj.modifiers.new('Weiche Steinkanten', 'BEVEL')
        mod.width, mod.segments = bevel, 3
        mod = obj.modifiers.new('Flaechennormalen', 'WEIGHTED_NORMAL')
        mod.keep_sharp = True
    return obj


def grid_faces(nx, ny):
    return [(j*nx+i, j*nx+i+1, (j+1)*nx+i+1, (j+1)*nx+i)
            for j in range(ny-1) for i in range(nx-1)]


def make_droplets(scene, mat):
    obj = mesh_object(scene, 'WF_Tropfen', np.zeros((FALL_COUNT+SPLASH_COUNT+SHRED_COUNT, 3)), [])
    obj.data.attributes.new('radius', 'FLOAT', 'POINT')
    group = bpy.data.node_groups.new('Tropfen sichtbar machen - keine Physik', 'GeometryNodeTree')
    group.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    group.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nodes, links = group.nodes, group.links
    src, dst = nodes.new('NodeGroupInput'), nodes.new('NodeGroupOutput')
    ico = nodes.new('GeometryNodeMeshIcoSphere')
    ico.inputs['Radius'].default_value = 1
    ico.inputs['Subdivisions'].default_value = 2
    smooth = nodes.new('GeometryNodeSetShadeSmooth')
    links.new(ico.outputs['Mesh'], smooth.inputs['Geometry'])
    setmat = nodes.new('GeometryNodeSetMaterial')
    setmat.inputs['Material'].default_value = mat
    links.new(smooth.outputs['Geometry'], setmat.inputs['Geometry'])
    radius = nodes.new('GeometryNodeInputNamedAttribute')
    radius.data_type = 'FLOAT'
    radius.inputs['Name'].default_value = 'radius'
    instance = nodes.new('GeometryNodeInstanceOnPoints')
    links.new(src.outputs['Geometry'], instance.inputs['Points'])
    links.new(setmat.outputs['Geometry'], instance.inputs['Instance'])
    links.new(radius.outputs['Attribute'], instance.inputs['Scale'])
    links.new(instance.outputs['Instances'], dst.inputs['Geometry'])
    src.location, radius.location = (-500,150), (-300,-180)
    ico.location, smooth.location, setmat.location = (-700,450), (-480,450), (-260,450)
    instance.location, dst.location = (0,150), (240,150)
    obj.modifiers.new('Nur Darstellung der Python-Teilchen', 'NODES').node_group = group
    return obj


def build_scene():
    """Erzeugt eine eigene Szene, vorhandene Szenen bleiben erhalten."""
    scene = bpy.data.scenes.new('Wasserfall - eigene Echtzeitphysik')
    scene['waterfall_demo'] = True
    try:
        scene.render.engine = 'BLENDER_EEVEE_NEXT'  # Blender 4.x
    except TypeError:
        scene.render.engine = 'BLENDER_EEVEE'  # Blender 5.x
    scene.render.resolution_x, scene.render.resolution_y = 1400, 1200
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.fps = 30
    scene.render.use_lock_interface = True
    scene.world = bpy.data.worlds.new('Wasserfall Studio')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (0.10,0.15,0.20,1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = 0.35
    scene.view_settings.view_transform = 'AgX'
    stone = [material('Basalt %d' % i, c, 0.65) for i,c in enumerate(
        [(0.065,0.095,0.105), (0.09,0.125,0.135), (0.115,0.15,0.16), (0.14,0.17,0.17)])]
    moss = material('Moos', (0.16,0.245,0.07), 0.92)
    water = material('Wasser - tiefes Tuerkis', (0.025,0.32,0.40), 0.17, 0.18, 0.28)
    falling = material('Wasser - fallender Strom', (0.24,0.68,0.77), 0.19, 0.15, 0.35)
    drops = material('Wasser - Spritzer', (0.50,0.82,0.87), 0.14, 0.15, 0.20)
    foam = material('Gischt', (0.72,0.90,0.89), 0.50)
    stage = material('Hintergrund', (0.022,0.032,0.045), 0.85)

    block(scene, 'Sockel', (0,-0.25,-0.65), (6.25,6.8,0.45), stone[0], 0.17)
    block(scene, 'Beckenboden', (0,-0.55,-0.30), (5.7,4.8,0.25), stone[1], 0.12)
    for x in (-2.85, 2.85):
        block(scene, 'Beckenrand seitlich', (x,-0.55,-0.03), (0.32,4.9,0.65), stone[2], 0.07)
    block(scene, 'Beckenrand vorne', (0,-2.94,-0.03), (5.9,0.30,0.65), stone[2], 0.08)
    block(scene, 'Beckenrand hinten', (0,1.73,-0.10), (5.9,0.30,0.50), stone[1], 0.08)
    rng = np.random.default_rng(42)
    for i, x in enumerate(np.linspace(-2.40,2.40,9)):
        height = rng.uniform(3.9,4.45)
        block(scene, 'Basaltsaeule %02d' % i, (x,2.1,height/2-0.4),
              (0.61,1.65,height), stone[i%4], 0.095)
        if i not in (3,4,5):
            block(scene, 'Moospolster', (x,1.96,height-0.37),
                  (0.51,1.18,0.065), moss, 0.025)
    block(scene, 'Quellstufe', (0,1.76,3.98), (2.65,2.3,0.35), stone[0], 0.08)
    for x in (-1.20,1.20):
        block(scene, 'Quellrand', (x,1.84,4.25), (0.25,2.4,0.35), stone[2], 0.06)
    # Kleine Felsen am Fuss; ausserhalb des direkten Wasserstroms.
    for i in range(12):
        x = rng.choice([-1,1]) * rng.uniform(1.25,2.35)
        y = rng.uniform(0.70,1.3)
        block(scene, 'Fels am Ufer', (x,y,0.13),
              (rng.uniform(.24,.6), rng.uniform(.25,.55), rng.uniform(.25,.65)), stone[i%4], .10)
    block(scene, 'Studioflaeche', (0,0,-0.96), (200,200,.15), stage, .0)

    model = WaterModel()
    verts = np.column_stack((model.x.ravel(), model.y.ravel(), np.full(GRID*GRID,SURFACE)))
    mesh_object(scene, 'WF_Becken', verts, grid_faces(GRID,GRID), water, True)
    # Eine einzige Flaeche vom Quellbecken ueber die Kante bis zum Aufprall.
    mesh_object(scene, 'WF_Strom', np.zeros((STREAM_COLS*STREAM_ROWS,3)),
                [tuple(reversed(f)) for f in grid_faces(STREAM_COLS,STREAM_ROWS)], water, True)
    make_droplets(scene, drops)
    # Gischtpunkte treiben auf der Oberflaeche; reine Visualisierung.
    foam_obj = mesh_object(scene, 'WF_Gischt', np.zeros((110*4,3)),
                           [(i*4,i*4+1,i*4+2,i*4+3) for i in range(110)], foam)

    camera_data = bpy.data.cameras.new('Kamera')
    camera = bpy.data.objects.new('Kamera', camera_data)
    scene.collection.objects.link(camera)
    camera.location = (9,-12,8.2)
    target = Vector((0,0.0,1.65))
    camera.rotation_euler = (target-camera.location).to_track_quat('-Z','Y').to_euler()
    camera_data.type, camera_data.ortho_scale = 'ORTHO', 10.1
    scene.camera = camera
    for name, pos, energy, color, size in [
        ('Weiches Hauptlicht', (1,-5,9), 1900,(.72,.87,1), 7),
        ('Warme Kante', (-4,3,7), 2200,(1,.72,.44), 5),
        ('Wasserreflex', (5,0,5), 1700,(.4,.85,1), 5)]:
        light = bpy.data.lights.new(name,'AREA')
        light.energy, light.color, light.shape, light.size = energy,color,'DISK',size
        obj = bpy.data.objects.new(name,light)
        scene.collection.objects.link(obj)
        obj.location = pos
        obj.rotation_euler = (Vector((0,0,1.4))-obj.location).to_track_quat('-Z','Y').to_euler()
    scene.cursor.location = (0,-1.45,SURFACE)
    if bpy.context.window:
        bpy.context.window.scene = scene
    return scene


class Runtime:
    def __init__(self, scene):
        self.scene = scene
        self.model = WaterModel()
        self.running = False
        self.callback = self.tick
        self.last = time.perf_counter()
        self.accumulator = 0.0
        self.ms = 0.0
        self.fps = 0.0
        self.pool = scene.objects['WF_Becken'].data
        clear_water_glass(self.pool.materials[0])
        if not scene.get('wf_glass_refraction_ready'):
            if hasattr(scene.eevee,'use_raytracing'):
                scene.eevee.use_raytracing = True
            scene['wf_glass_refraction_ready'] = True
        self.sheet_obj = scene.objects['WF_Strom']
        self.sheet = self.sheet_obj.data
        self.drops = scene.objects['WF_Tropfen'].data
        count = FALL_COUNT+SPLASH_COUNT+SHRED_COUNT
        if len(self.drops.vertices) != count:
            self.drops.clear_geometry()
            self.drops.from_pydata(np.zeros((count,3)),[],[])
            if self.drops.attributes.get('radius') is None:
                self.drops.attributes.new('radius','FLOAT','POINT')
        # Die Punkte werden als kleine, klare Wassertropfen instanziert.
        # Ihr Material wird im Geometry-Nodes-Baum zugewiesen.
        for modifier in scene.objects['WF_Tropfen'].modifiers:
            if modifier.type == 'NODES' and modifier.node_group:
                for node in modifier.node_group.nodes:
                    if node.bl_idname == 'GeometryNodeSetMaterial':
                        drop_material = node.inputs['Material'].default_value
                        if drop_material:
                            clear_water_glass(drop_material)
        self.foam = scene.objects['WF_Gischt'].data
        self.pool_xyz = np.column_stack((self.model.x.ravel(),self.model.y.ravel(),self.model.h.ravel()))
        line_u = np.linspace(-1,1,STREAM_COLS)
        line_age = np.linspace(0,FALL_TIME,FALL_ROWS)
        self.u,self.flight = np.meshgrid(line_u,line_age)
        self.tear_u,self.tear_age = np.meshgrid((line_u[:-1]+line_u[1:])*.5,
                                               (line_age[:-1]+line_age[1:])*.5)
        # Zur Kante hin feinere Abstaende, passend zu den ersten Fallsegmenten.
        self.sx,self.sy = np.meshgrid(np.linspace(-CHANNEL_HALF_WIDTH,CHANNEL_HALF_WIDTH,STREAM_COLS),
            SOURCE_Y+(2.9-SOURCE_Y)*np.linspace(1,0,SOURCE_ROWS)**1.5)
        self.configure_stream_mesh()
        rng = np.random.default_rng(13)
        self.foam_phase = rng.uniform(0,1,110)
        self.foam_angle = rng.uniform(0,2*math.pi,110)
        self.foam_radius = rng.uniform(.018,.04,110)
        self.update_meshes()

    def configure_stream_mesh(self):
        """Gemeinsame Kantenpunkte, konsistente Normalen und stetiges Material."""
        mesh = self.sheet
        if len(mesh.vertices) != STREAM_COLS*STREAM_ROWS or not mesh.get('continuous_surface_v1'):
            mesh.clear_geometry()
            mesh.from_pydata(np.zeros((STREAM_COLS*STREAM_ROWS,3)), [],
                [tuple(reversed(f)) for f in grid_faces(STREAM_COLS,STREAM_ROWS)])
            mesh['continuous_surface_v1'] = True
            for poly in mesh.polygons:
                poly.use_smooth = True

        # Alte Versionen besassen hier eine zweite, separat schattierte Flaeche.
        legacy = self.scene.objects.get('WF_Quelle')
        if legacy:
            legacy.hide_viewport = True
            legacy.hide_render = True
            legacy['replaced_by'] = 'WF_Strom: durchgehende Wasseroberflaeche'

        blend = np.clip((.5*9.81*self.flight[1:]**2)/.85, 0, 1)
        blend = blend*blend*(3-2*blend)
        blend = np.concatenate((np.zeros((SOURCE_ROWS,STREAM_COLS)),blend)).astype(np.float32)
        attr = mesh.attributes.get('wf_stream_mix')
        if attr is None:
            attr = mesh.attributes.new('wf_stream_mix','FLOAT','POINT')
        attr.data.foreach_set('value',blend.ravel())
        mat = bpy.data.materials.get('WF_Durchgehendes_Wasser')
        if mat is None:
            base = (legacy.data.materials[0] if legacy and legacy.data.materials
                    else bpy.data.materials.get('Wasser - tiefes Tuerkis'))
            mat = base.copy() if base else material('WF_Durchgehendes_Wasser',(.025,.32,.40),.17,.18,.30)
            mat.name = 'WF_Durchgehendes_Wasser'
        clear_water_glass(mat)
        if not mat.get('wf_stream_material_ready'):
            nodes,links = mat.node_tree.nodes,mat.node_tree.links
            attr_node = nodes.new('ShaderNodeAttribute')
            attr_node.attribute_name = 'wf_stream_mix'
            mix = nodes.new('ShaderNodeMixRGB')
            mix.inputs[1].default_value = (.025,.32,.40,1)
            mix.inputs[2].default_value = (.24,.68,.77,1)
            links.new(attr_node.outputs['Fac'],mix.inputs[0])
            output = next((n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output),None)
            shader = (output.inputs['Surface'].links[0].from_node
                      if output and output.inputs['Surface'].is_linked else None)
            color_socket = shader.inputs.get('Base Color') if shader else None
            if color_socket is None and shader:
                color_socket = shader.inputs.get('Color')
            if color_socket is not None and shader.type != 'BSDF_GLASS':
                links.new(mix.outputs['Color'],color_socket)
            mat['wf_stream_material_ready'] = True
        # Bei klarem Glas dessen vorhandene Farbe erhalten. Die gemeinsame
        # Oberflaeche liefert den stetigen Uebergang bereits durch ihre Normalen.
        output = next((n for n in mat.node_tree.nodes
                       if n.type == 'OUTPUT_MATERIAL' and n.is_active_output),None)
        shader = (output.inputs['Surface'].links[0].from_node
                  if output and output.inputs['Surface'].is_linked else None)
        if shader and shader.type == 'BSDF_GLASS':
            for link in list(shader.inputs['Color'].links):
                fac = link.from_node.inputs.get('Fac') if link.from_node.type == 'MIX_RGB' else None
                if fac and fac.is_linked:
                    owner = fac.links[0].from_node
                    if owner.type == 'ATTRIBUTE' and owner.attribute_name == 'wf_stream_mix':
                        mat.node_tree.links.remove(link)
        mesh.materials.clear()
        mesh.materials.append(mat)

        # Naeherung fuer konstanten Durchfluss: Dicke * Breite * Tempo = konstant.
        # Die Schicht ist im Becken 7.5 cm tief und wird im Fall duenner.
        age = self.flight[1:,0]
        fall_weight = FLOW_SPEED/(np.sqrt(FLOW_SPEED**2+(9.81*age)**2)*(1+.05*age**2))
        self.thickness_weights = np.concatenate((np.ones(SOURCE_ROWS),fall_weight))
        group = self.sheet_obj.vertex_groups.get('Wasserdicke')
        if group is None:
            group = self.sheet_obj.vertex_groups.new(name='Wasserdicke')
        for row,weight in enumerate(self.thickness_weights):
            group.add(list(range(row*STREAM_COLS,(row+1)*STREAM_COLS)),float(weight),'REPLACE')
        self.configure_breakup_geometry()
        solid = self.sheet_obj.modifiers.get('Wasserschicht mit abnehmender Dicke')
        tear = self.sheet_obj.modifiers['Mitfallende Aufrisse']
        if solid and list(self.sheet_obj.modifiers).index(solid) < list(self.sheet_obj.modifiers).index(tear):
            # Nur der von diesem Skript erzeugte Dicken-Modifier wird neu geordnet.
            self.sheet_obj.modifiers.remove(solid)
            solid = None
        if solid is None:
            solid = self.sheet_obj.modifiers.new('Wasserschicht mit abnehmender Dicke','SOLIDIFY')
        solid.thickness = .075
        solid.offset = -1.0
        solid.vertex_group = group.name
        solid.thickness_vertex_group = 0.0
        solid.use_rim = True
        mesh.update()

    def configure_breakup_geometry(self):
        self.tear_attr = self.sheet.attributes.get('wf_tear')
        if self.tear_attr is None:
            self.tear_attr = self.sheet.attributes.new('wf_tear','BOOLEAN','FACE')
        tree = bpy.data.node_groups.get('WF_Aufriss_Geometrie')
        if tree is None:
            tree = bpy.data.node_groups.new('WF_Aufriss_Geometrie','GeometryNodeTree')
            tree.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
            tree.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
            nodes,links = tree.nodes,tree.links
            src,dst = nodes.new('NodeGroupInput'),nodes.new('NodeGroupOutput')
            attr = nodes.new('GeometryNodeInputNamedAttribute')
            attr.data_type = 'BOOLEAN'
            attr.inputs['Name'].default_value = 'wf_tear'
            remove = nodes.new('GeometryNodeDeleteGeometry')
            remove.domain,remove.mode = 'FACE','ALL'
            links.new(src.outputs['Geometry'],remove.inputs['Geometry'])
            links.new(attr.outputs['Attribute'],remove.inputs['Selection'])
            smooth = nodes.new('GeometryNodeSubdivisionSurface')
            smooth.inputs['Level'].default_value = 1
            links.new(remove.outputs['Geometry'],smooth.inputs['Mesh'])
            links.new(smooth.outputs['Mesh'],dst.inputs['Geometry'])
            src.location,attr.location = (-500,150),(-500,-100)
            remove.location,smooth.location,dst.location = (-240,150),(0,150),(240,150)
        mod = self.sheet_obj.modifiers.get('Mitfallende Aufrisse')
        if mod is None:
            mod = self.sheet_obj.modifiers.new('Mitfallende Aufrisse','NODES')
        mod.node_group = tree

    def update_meshes(self):
        m,t = self.model,self.model.t
        self.pool_xyz[:,2] = SURFACE+m.h.ravel()
        self.pool.vertices.foreach_set('co',self.pool_xyz.ravel())
        self.pool.update()

        # Oberes Becken und Fall nutzen dieselbe Randreihe und dieselbe Breite.
        # Am Austritt ist die Bahn horizontal: z = z0 - g*t*t/2.
        # Die zeitversetzte Zuflussstruktur setzt auch die lokale Steigung fort.
        sz = SOURCE_Z+m.source_offset(self.sx,self.sy,t)
        top = np.stack((self.sx,self.sy,sz),axis=-1)
        fall = m.stream_position(self.u,self.flight,t)
        # Fallreihe 0 entspricht exakt der letzten Beckenreihe: nur einmal speichern.
        xyz = np.concatenate((top,fall[1:]),axis=0).astype(np.float32)
        self.sheet.vertices.foreach_set('co',xyz.ravel())
        cut = ((m.tear_margin(self.tear_u,self.tear_age,t) < 0)
               & (self.tear_age > .22) & (m.breakup_strength > .001))
        cut = np.concatenate((np.zeros((SOURCE_ROWS-1,STREAM_COLS-1),dtype=bool),cut))
        self.tear_attr.data.foreach_set('value',cut.ravel())
        self.cut_fraction = float(cut[SOURCE_ROWS-1:].mean())
        self.sheet.update()

        xyz = np.concatenate((m.fall,m.splash,m.shred))
        radius = np.concatenate((DROP_DISPLAY_SCALE*m.fall_r,
            DROP_DISPLAY_SCALE*np.where(m.life>0,m.splash_r,0),
            np.where(m.shred_life>0,m.shred_r,0)))
        self.drops.vertices.foreach_set('co',xyz.ravel())
        self.drops.attributes['radius'].data.foreach_set('value',radius.astype(np.float32))
        self.drops.update()

        # Kleine Gischtflecken am Aufprall, anschliessend nach aussen treibend.
        age = (self.foam_phase+t*.43)%1
        fx = np.cos(self.foam_angle)*(.12+age*.95)*1.3
        fy = -.10+np.sin(self.foam_angle)*(.08+age*.48)-age*.15
        iy = np.clip(((fy-YMIN)/(YMAX-YMIN)*(GRID-1)).astype(int),0,GRID-1)
        ix = np.clip(((fx-XMIN)/(XMAX-XMIN)*(GRID-1)).astype(int),0,GRID-1)
        fz = SURFACE+m.h[iy,ix]+.008
        r = self.foam_radius*(1-age)
        corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        fv = np.empty((110,4,3),dtype=np.float32)
        fv[:,:,0] = fx[:,None]+r[:,None]*corners[:,0]
        fv[:,:,1] = fy[:,None]+r[:,None]*corners[:,1]
        fv[:,:,2] = fz[:,None]
        self.foam.vertices.foreach_set('co',fv.ravel())
        self.foam.update()

    def start(self):
        if not bpy.app.timers.is_registered(self.callback):
            self.running = True
            self.last = time.perf_counter()
            bpy.app.timers.register(self.callback,first_interval=.05)

    def stop(self):
        self.running = False
        if bpy.app.timers.is_registered(self.callback):
            bpy.app.timers.unregister(self.callback)

    def tick(self):
        if not self.running:
            return None
        try:
            if not self.scene.get('waterfall_demo'):
                self.running = False
                return None
            if bpy.context.scene != self.scene:
                self.last = time.perf_counter()
                return .2
            begin = time.perf_counter()
            delta = begin-self.last
            self.last = begin
            settings = self.scene.waterfall_controls
            self.model.breakup_strength = settings.breakup_strength
            self.accumulator += min(delta,.08)*settings.time_scale
            steps = 0
            while self.accumulator >= DT and steps < 16:
                self.model.step(DT,settings.wave_speed,settings.damping)
                self.accumulator -= DT
                steps += 1
            self.accumulator = min(self.accumulator, DT*2)
            self.update_meshes()
            self.ms = .8*self.ms+.2*(time.perf_counter()-begin)*1000
            if delta > 0:
                self.fps = .8*self.fps+.2/delta
            for window in bpy.context.window_manager.windows:
                if window.scene == self.scene:
                    for area in window.screen.areas:
                        if area.type == 'VIEW_3D':
                            area.tag_redraw()
            return max(.001,1/30-(time.perf_counter()-begin))
        except ReferenceError:  # Datei/Szene wurde geschlossen.
            self.running = False
            return None
        except Exception:
            import traceback
            traceback.print_exc()
            self.running = False
            return None


if bpy is not None:
    class WATERFALL_PG_controls(bpy.types.PropertyGroup):
        time_scale: FloatProperty(name='Zeitfaktor',default=1,min=.1,max=1.5)
        wave_speed: FloatProperty(name='Wellentempo',default=1.6,min=.4,max=3.0)
        damping: FloatProperty(name='Daempfung',default=.75,min=.15,max=3.0)
        breakup_strength: FloatProperty(name='Zerreissen',default=1,min=0,max=1,
            description='Visueller Film-Aufriss; keine gekoppelte Fluessigkeitsberechnung')

    class WATERFALL_OT_toggle(bpy.types.Operator):
        bl_idname = 'waterfall.toggle'
        bl_label = 'Start / Pause'
        def execute(self, context):
            rt = bpy.app.driver_namespace.get(KEY)
            if rt:
                rt.stop() if rt.running else rt.start()
            return {'FINISHED'}

    class WATERFALL_OT_reset(bpy.types.Operator):
        bl_idname = 'waterfall.reset'
        bl_label = 'Neu starten'
        def execute(self, context):
            rt = bpy.app.driver_namespace.get(KEY)
            if rt:
                rt.model = WaterModel()
                rt.accumulator = 0
                rt.update_meshes()
            return {'FINISHED'}

    class WATERFALL_OT_impulse(bpy.types.Operator):
        bl_idname = 'waterfall.impulse'
        bl_label = 'Wellenimpuls'
        bl_description = 'Erzeugt an der Position des 3D-Cursors eine Welle'
        def execute(self, context):
            rt = bpy.app.driver_namespace.get(KEY)
            if rt:
                x,y,_ = context.scene.cursor.location
                rt.model.kick(x,y,-3.0,.22)
                if not rt.running:
                    rt.model.step()
                    rt.update_meshes()
            return {'FINISHED'}

    class WATERFALL_PT_panel(bpy.types.Panel):
        bl_label = 'Wasserfall / Echtzeit'
        bl_idname = 'WATERFALL_PT_panel'
        bl_space_type = 'VIEW_3D'
        bl_region_type = 'UI'
        bl_category = 'Wasserfall'
        @classmethod
        def poll(cls,context):
            return context.scene.get('waterfall_demo',False)
        def draw(self,context):
            layout = self.layout
            rt = bpy.app.driver_namespace.get(KEY)
            layout.label(text='Eigene Python-Physik',icon='EXPERIMENTAL')
            layout.label(text='Schwerkraft + Tropfen + Wellen')
            layout.separator()
            if rt:
                layout.operator('waterfall.toggle',text='Pause' if rt.running else 'Start',
                                icon='PAUSE' if rt.running else 'PLAY')
                row = layout.row(align=True)
                row.operator('waterfall.reset',icon='FILE_REFRESH')
                row.operator('waterfall.impulse',icon='FORCE_HARMONIC')
                layout.separator()
                settings = context.scene.waterfall_controls
                layout.prop(settings,'time_scale',slider=True)
                layout.prop(settings,'wave_speed',slider=True)
                layout.prop(settings,'damping',slider=True)
                layout.prop(settings,'breakup_strength',slider=True)
                layout.separator()
                layout.label(text='Live: %.0f Updates/s | %.1f ms' % (rt.fps,rt.ms))
                layout.label(text='Wellen: 97 x 97 Gitterpunkte')
                layout.label(text='Tropfen: %d / %d aktiv' %
                    (FALL_COUNT+np.count_nonzero(rt.model.life>0)+np.count_nonzero(rt.model.shred_life>0),
                     FALL_COUNT+SPLASH_COUNT+SHRED_COUNT))
                layout.label(text='Aufriss: visuelle Naeherung')
                layout.label(text='Kein Backen. Keine Fluid-Modifier.')
                layout.label(text='Wellenimpuls am 3D-Cursor.')
            else:
                layout.label(text='START_Wasserfall.py ausfuehren.')

    CLASSES = (WATERFALL_PG_controls,WATERFALL_OT_toggle,WATERFALL_OT_reset,
               WATERFALL_OT_impulse,WATERFALL_PT_panel)


def configure_view(scene):
    if not bpy.context.window:
        return
    bpy.context.window.scene = scene
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                space = area.spaces.active
                space.overlay.show_overlays = False
                space.shading.type = 'MATERIAL'
                space.shading.use_scene_world = False
                space.show_region_ui = True
                space.region_3d.view_rotation = scene.camera.rotation_euler.to_quaternion()
                space.region_3d.view_distance = 12.5
                space.region_3d.view_location = (0,0,1.65)
                space.region_3d.view_perspective = 'ORTHO'
                for panel in space.region_quadviews:
                    panel.view_distance = 12.5
    # Der eigene Reiter wird nach der ersten UI-Aktualisierung aktiviert.
    def select_tab():
        for window in bpy.context.window_manager.windows:
            if window.scene == scene:
                for area in window.screen.areas:
                    if area.type == 'VIEW_3D':
                        try:
                            area.spaces.active.active_panel_category = 'Wasserfall'
                        except (AttributeError,TypeError):
                            pass
        return None
    if not bpy.app.background:
        bpy.app.timers.register(select_tab,first_interval=.5)


def main():
    if bpy is None:
        raise RuntimeError('Dieses Skript in Blender ausfuehren.')
    previous = bpy.app.driver_namespace.pop(KEY,None)
    if previous:
        previous.stop()
    # Erneutes Ausfuehren erzeugt weder doppelte Timer noch doppelte Panels.
    if hasattr(bpy.types.Scene,'waterfall_controls'):
        del bpy.types.Scene.waterfall_controls
    for cls in reversed(CLASSES):
        old = getattr(bpy.types,cls.__name__,None)
        if old:
            bpy.utils.unregister_class(old)
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.waterfall_controls = PointerProperty(type=WATERFALL_PG_controls)
    scene = bpy.context.scene
    fresh_scene = not scene.get('waterfall_demo')
    if fresh_scene:
        scene = build_scene()
    rt = Runtime(scene)
    bpy.app.driver_namespace[KEY] = rt
    # Etwas Einschwingen fuer eine sofort sichtbare Szene.
    for _ in range(120):
        rt.model.step()
    rt.update_meshes()
    if fresh_scene:
        configure_view(scene)
    source_path = globals().get('__file__','')
    if source_path and os.path.isfile(source_path):
        text = bpy.data.texts.get('START_Wasserfall.py')
        if text is None:
            text = bpy.data.texts.new('START_Wasserfall.py')
        with open(source_path,encoding='utf-8') as file:
            text.from_string(file.read())
        text.use_module = False
    if not bpy.app.background:
        rt.start()
    print('WASSERFALL_READY: eigene Physik; Bedienung: N > Wasserfall')
    return rt


if __name__ == '__main__':
    main()
