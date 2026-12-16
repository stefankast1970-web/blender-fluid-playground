"""Eigener PBF-Wasserfall. Python steuert einen eigenen CPU-Kern per ctypes.

Gekoppelte, gleich schwere Teilchen fuer beide Becken und den Fall.
Kein Mantaflow, kein Fluid-Modifier, keine vorgeschriebene Wasserfilm-Geometrie.
PBF-Dichtekorrektur nach Macklin/Mueller 2013. Kohäsion ist eine Naeherung.
In Blender ausfuehren; Start/Pause und Vergleich unter N > PBF Wasser.
"""
import ctypes as ct
import os
import runpy
import time
from pathlib import Path
import numpy as np

try:
    import bpy
    from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty
except ImportError:
    bpy = None

ROOT = Path(__file__).resolve().parent
KEY = 'eigener_pbf_wasserfall_runtime'
SPACING = .11
STEP = 1/90


class PBFModel:
    """Native solver state; returned arrays are views valid until the next mutation."""
    def __init__(self, spacing=SPACING):
        self.spacing = spacing
        self.lib = ct.CDLL(str(ROOT/'pbf_core.dll'))
        L = self.lib
        ptr = ct.c_void_p
        fp = ct.POINTER(ct.c_float)
        ip = ct.POINTER(ct.c_int)
        signatures = {
            'pbf_create': ([ct.c_float], ptr),
            'pbf_destroy': ([ptr], None), 'pbf_reset': ([ptr], None),
            'pbf_count': ([ptr], ct.c_int),
            'pbf_positions': ([ptr], fp), 'pbf_velocities': ([ptr], fp),
            'pbf_radii': ([ptr], fp), 'pbf_metrics': ([ptr], fp),
            'pbf_set_state': ([ptr,fp,fp,ct.c_int], None),
            'pbf_step': ([ptr,ct.c_float,ct.c_int,ct.c_float,ct.c_float,ct.c_float,ct.c_float], None),
            'pbf_surface': ([ptr,ct.c_float], None),
            'pbf_vertex_count': ([ptr], ct.c_int), 'pbf_face_count': ([ptr], ct.c_int),
            'pbf_vertices': ([ptr], fp), 'pbf_faces': ([ptr], ip),
        }
        for name, (args,result) in signatures.items():
            fn=getattr(L,name);fn.argtypes=args;fn.restype=result
        self.handle=L.pbf_create(spacing)
        if not self.handle:
            raise RuntimeError('PBF-Kern konnte nicht initialisiert werden.')

    @property
    def count(self): return self.lib.pbf_count(self.handle)
    @property
    def positions(self):
        return np.ctypeslib.as_array(self.lib.pbf_positions(self.handle),shape=(self.count*3,)).reshape(-1,3)
    @property
    def velocities(self):
        return np.ctypeslib.as_array(self.lib.pbf_velocities(self.handle),shape=(self.count*3,)).reshape(-1,3)
    @property
    def radii(self):
        return np.ctypeslib.as_array(self.lib.pbf_radii(self.handle),shape=(self.count,))
    @property
    def metrics(self):
        return np.ctypeslib.as_array(self.lib.pbf_metrics(self.handle),shape=(8,)).copy()
    def step(self, dt=STEP, iterations=4, viscosity=.015, cohesion=.5, pump=1., gravity=9.81):
        self.lib.pbf_step(self.handle,dt,iterations,viscosity,cohesion,pump,gravity)
    def surface(self,resolution=.10):
        self.lib.pbf_surface(self.handle,resolution)
        nv=self.lib.pbf_vertex_count(self.handle);nf=self.lib.pbf_face_count(self.handle)
        verts=np.ctypeslib.as_array(self.lib.pbf_vertices(self.handle),shape=(nv*3,)).reshape(-1,3)
        faces=np.ctypeslib.as_array(self.lib.pbf_faces(self.handle),shape=(nf*3,)).reshape(-1,3)
        return verts,faces
    def set_state(self,positions,velocities=None):
        p=np.ascontiguousarray(positions,dtype=np.float32)
        v=np.zeros_like(p) if velocities is None else np.ascontiguousarray(velocities,dtype=np.float32)
        assert p.ndim==2 and p.shape[1]==3 and p.shape==v.shape
        self.lib.pbf_set_state(self.handle,p.ctypes.data_as(ct.POINTER(ct.c_float)),
                               v.ctypes.data_as(ct.POINTER(ct.c_float)),len(p))
    def reset(self): self.lib.pbf_reset(self.handle)
    def close(self):
        if self.handle:
            self.lib.pbf_destroy(self.handle);self.handle=None
    def __del__(self):
        if getattr(self,'handle',None):self.close()


def build_scene():
    env=runpy.run_path(str(ROOT/'wasserfall_echtzeit.py'))
    scene=env['build_scene']()
    scene.name='Wasserfall - PBF Teilchenphysik'
    scene['pbf_demo']=True
    # These four placeholder objects belong to this freshly created scene only.
    for obj in list(scene.objects):
        if obj.name.startswith(('WF_','Quellrand')):
            bpy.data.objects.remove(obj,do_unlink=True)
    stone=next(o.data.materials[0] for o in scene.objects if o.name.startswith('Quellstufe'))
    for x in (-1.20,1.20):
        env['block'](scene,'PBF Quellwand',(x,1.835,4.34),(.25,2.43,.68),stone,.06)
    env['block'](scene,'PBF Rueckwand',(0,3.075,4.34),(2.65,.17,.68),stone,.05)
    water=env['material']('PBF Klares Wasser',(1,1,1),.035)
    env['clear_water_glass'](water)
    mesh=bpy.data.meshes.new('PBF Wasseroberflaeche')
    mesh.materials.append(water)
    obj=bpy.data.objects.new('PBF Wasser - aus Teilchendichte',mesh)
    obj['pbf_surface']=True;scene.collection.objects.link(obj)
    pointmesh=bpy.data.meshes.new('PBF Rechenteilchen')
    pointobj=bpy.data.objects.new('PBF Teilchen und freie Tropfen',pointmesh)
    pointobj['pbf_points']=True;scene.collection.objects.link(pointobj)
    group=bpy.data.node_groups.new('PBF Teilchen zeigen','GeometryNodeTree')
    group.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    group.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    n,l=group.nodes,group.links
    src=n.new('NodeGroupInput');dst=n.new('NodeGroupOutput')
    ico=n.new('GeometryNodeMeshIcoSphere');ico.inputs['Radius'].default_value=1
    ico.inputs['Subdivisions'].default_value=2
    shade=n.new('GeometryNodeSetShadeSmooth');l.new(ico.outputs['Mesh'],shade.inputs['Geometry'])
    mat=n.new('GeometryNodeSetMaterial');mat.inputs['Material'].default_value=water
    l.new(shade.outputs['Geometry'],mat.inputs['Geometry'])
    attr=n.new('GeometryNodeInputNamedAttribute');attr.data_type='FLOAT';attr.inputs['Name'].default_value='radius'
    inst=n.new('GeometryNodeInstanceOnPoints')
    l.new(src.outputs['Geometry'],inst.inputs['Points']);l.new(mat.outputs['Geometry'],inst.inputs['Instance'])
    l.new(attr.outputs['Attribute'],inst.inputs['Scale']);l.new(inst.outputs['Instances'],dst.inputs['Geometry'])
    pointobj.modifiers.new('Teilchendarstellung','NODES').node_group=group
    if hasattr(scene.eevee,'use_raytracing'):scene.eevee.use_raytracing=True
    scene.render.resolution_percentage=75
    scene.eevee.taa_render_samples=32
    scene.eevee.taa_samples=16
    env['configure_view'](scene)
    return scene


class Runtime:
    def __init__(self,scene):
        self.scene=scene;self.model=PBFModel();self.running=False
        self.callback=self.tick;self.last=time.perf_counter();self.accumulator=0
        self.ms=0;self.ups=0;self.simratio=0;self.error='';self.max_backlog=0
        self.surface_obj=next(o for o in scene.objects if o.get('pbf_surface'))
        self.points_obj=next(o for o in scene.objects if o.get('pbf_points'))
        self.frame=0;self.last_display=None
        self.setup_points()

    def setup_points(self):
        mesh=self.points_obj.data
        if len(mesh.vertices)!=self.model.count:
            mesh.clear_geometry();mesh.from_pydata(np.zeros((self.model.count,3)),[],[])
        if not mesh.attributes.get('radius'):mesh.attributes.new('radius','FLOAT','POINT')

    def update_meshes(self):
        controls=self.scene.pbf_controls
        mesh=self.points_obj.data
        mesh.vertices.foreach_set('co',self.model.positions.ravel())
        radii=np.full(self.model.count,SPACING*.34,dtype=np.float32) if controls.particles else self.model.radii
        mesh.attributes['radius'].data.foreach_set('value',radii);mesh.update()
        self.surface_obj.hide_viewport=controls.particles
        self.surface_obj.hide_render=controls.particles
        if not controls.particles:
            verts,faces=self.model.surface(controls.voxel)
            surf=self.surface_obj.data
            surf.clear_geometry()
            surf.vertices.add(len(verts));surf.vertices.foreach_set('co',verts.ravel())
            surf.loops.add(len(faces)*3);surf.loops.foreach_set('vertex_index',faces.ravel())
            surf.polygons.add(len(faces))
            surf.polygons.foreach_set('loop_start',np.arange(len(faces),dtype=np.int32)*3)
            surf.polygons.foreach_set('loop_total',np.full(len(faces),3,dtype=np.int32))
            surf.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool))
            surf.update()
        self.last_display=controls.particles

    def advance(self,steps=3):
        c=self.scene.pbf_controls
        for _ in range(steps):self.model.step(iterations=c.iterations,viscosity=c.viscosity,cohesion=c.cohesion,pump=c.pump)
        self.update_meshes()

    def tick(self):
        if not self.running:return None
        try:
            start=time.perf_counter();elapsed=min(.25,start-self.last);self.last=start
            c=self.scene.pbf_controls
            self.accumulator=min(self.accumulator+elapsed*c.speed,.1)
            steps=min(8,int(self.accumulator/STEP))
            for _ in range(steps):
                self.model.step(iterations=c.iterations,viscosity=c.viscosity,cohesion=c.cohesion,pump=c.pump)
            self.accumulator-=steps*STEP
            self.update_meshes()
            now=time.perf_counter();self.ms=(now-start)*1000
            self.ups=1/max(elapsed,1e-6);self.simratio=steps*STEP/max(elapsed,1e-6)
            for window in bpy.context.window_manager.windows:
                if window.scene==self.scene:
                    for area in window.screen.areas:
                        if area.type=='VIEW_3D':area.tag_redraw()
            return max(.001,1/30-(now-start))
        except Exception as exc:
            import traceback
            traceback.print_exc();self.error=str(exc);self.running=False;return None

    def start(self):
        if not self.running:
            self.running=True;self.last=time.perf_counter();self.accumulator=0
            bpy.app.timers.register(self.callback,first_interval=.01)
    def stop(self):
        self.running=False
        if bpy.app.timers.is_registered(self.callback):bpy.app.timers.unregister(self.callback)


if bpy:
    def refresh_display(self,context):
        rt=bpy.app.driver_namespace.get(KEY)
        if rt and rt.scene==context.scene and not rt.running:
            rt.update_meshes()

    class PBF_PG_controls(bpy.types.PropertyGroup):
        speed:FloatProperty(name='Zeitfaktor',default=1,min=.1,max=1.5)
        iterations:IntProperty(name='Dichte-Iterationen',default=4,min=1,max=8)
        viscosity:FloatProperty(name='Viskositaet',default=.015,min=0,max=.08)
        cohesion:FloatProperty(name='Zusammenhalt',description='Begrenzte negative Dichtekorrektur; keine kalibrierte Oberflaechenspannung',default=.5,min=0,max=1)
        pump:FloatProperty(name='Rueckfoerderung',default=1,min=0,max=1.5)
        voxel:FloatProperty(name='Oberflaechenraster',default=.10,min=.055,max=.15,precision=3,subtype='DISTANCE',update=refresh_display)
        particles:BoolProperty(name='Rechenteilchen zeigen',default=False,update=refresh_display)

    class PBF_OT_toggle(bpy.types.Operator):
        bl_idname='pbf_water.toggle';bl_label='Start/Pause'
        def execute(self,context):
            rt=bpy.app.driver_namespace.get(KEY)
            if rt:
                rt.stop() if rt.running else rt.start()
            return {'FINISHED'}

    class PBF_OT_reset(bpy.types.Operator):
        bl_idname='pbf_water.reset';bl_label='Neu starten'
        def execute(self,context):
            rt=bpy.app.driver_namespace.get(KEY)
            if rt:rt.model.reset();rt.setup_points();rt.advance(4)
            return {'FINISHED'}

    class PBF_OT_step(bpy.types.Operator):
        bl_idname='pbf_water.step';bl_label='Einzelschritt'
        def execute(self,context):
            rt=bpy.app.driver_namespace.get(KEY)
            if rt:rt.stop();rt.advance(1)
            return {'FINISHED'}

    class PBF_PT_panel(bpy.types.Panel):
        bl_label='Eigene PBF-Simulation';bl_idname='PBF_PT_panel'
        bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='PBF Wasser'
        @classmethod
        def poll(cls,context):return bool(context.scene.get('pbf_demo'))
        def draw(self,context):
            l=self.layout;c=context.scene.pbf_controls;rt=bpy.app.driver_namespace.get(KEY)
            l.label(text='Becken, Fall und Aufprall gekoppelt')
            l.operator('pbf_water.toggle',text='Pause' if rt and rt.running else 'Start',icon='PAUSE' if rt and rt.running else 'PLAY')
            row=l.row(align=True);row.operator('pbf_water.reset');row.operator('pbf_water.step')
            for name in ('speed','pump','iterations','viscosity','cohesion'):l.prop(c,name)
            l.separator();l.prop(c,'particles');l.prop(c,'voxel')
            if rt:
                m=rt.model.metrics
                l.label(text=f'{rt.model.count:,} Wasserteilchen'.replace(',','.'))
                l.label(text=f'{rt.ups:.0f} Updates/s | {rt.ms:.1f} ms Arbeit')
                l.label(text=f'Simulationszeit: {m[6]:.1f} s')
                l.label(text=f'Kompression RMS: {m[0]*100:.1f} %')
                l.label(text=f'Simulations-Tempo: {rt.simratio:.2f}x')
                l.label(text=f'Im Fall: {int(m[4])} | zurueck: {int(m[5])}')
                l.label(text='PBF: eigener CPU-Kern, Python-Steuerung')
                if rt.error:l.label(text=rt.error,icon='ERROR')

    CLASSES=(PBF_PG_controls,PBF_OT_toggle,PBF_OT_reset,PBF_OT_step,PBF_PT_panel)


def main():
    if bpy is None:raise RuntimeError('In Blender ausfuehren.')
    previous=bpy.app.driver_namespace.pop(KEY,None)
    if previous:previous.stop();previous.model.close()
    legacy=bpy.app.driver_namespace.get('echtzeit_wasserfall_runtime')
    if legacy:legacy.stop()
    if hasattr(bpy.types.Scene,'pbf_controls'):del bpy.types.Scene.pbf_controls
    for cls in reversed(CLASSES):
        old=getattr(bpy.types,cls.__name__,None)
        if old:bpy.utils.unregister_class(old)
    for cls in CLASSES:bpy.utils.register_class(cls)
    bpy.types.Scene.pbf_controls=PointerProperty(type=PBF_PG_controls)
    scene=bpy.context.scene
    if not scene.get('pbf_demo'):scene=build_scene()
    if not scene.get('pbf_preview_ready'):
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type=='VIEW_3D':
                    area.spaces.active.shading.use_scene_world=True
                    area.spaces.active.shading.use_scene_lights=True
        scene['pbf_preview_ready']=True
    rt=Runtime(scene);bpy.app.driver_namespace[KEY]=rt
    # Short settling only. Subsequent motion is entirely solved from particle state.
    rt.advance(24)
    text=bpy.data.texts.get('START_PBF.py') or bpy.data.texts.new('START_PBF.py')
    # Keep a portable entry point: external files resolve relative to the blend file.
    text.from_string("import os, runpy, bpy\nrunpy.run_path(os.path.join(os.path.dirname(bpy.data.filepath), 'wasserfall_pbf.py'), run_name='__main__')\n")
    if not bpy.app.background:
        rt.start()
        def select_tab():
            for window in bpy.context.window_manager.windows:
                if window.scene==scene:
                    for area in window.screen.areas:
                        if area.type=='VIEW_3D':
                            area.spaces.active.show_region_ui=True
                            try:area.spaces.active.active_panel_category='PBF Wasser'
                            except (AttributeError,TypeError):pass
            return None
        bpy.app.timers.register(select_tab,first_interval=.5)
    print(f'PBF_READY: {rt.model.count} coupled particles; own CPU kernel')
    return rt


if __name__=='__main__':main()
