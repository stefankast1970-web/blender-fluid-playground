"""PBF auf DirectCompute. Python/Blender steuert eigene HLSL-GPU-Kernels.

Physik und Dichteoberflaeche auf der GPU; Mesh-Uebergabe an Blender auf der CPU.
Kein Mantaflow, kein CUDA-Toolkit und keine externe Fluid-Bibliothek.
"""
import ctypes as ct
import os
import runpy
import time
from pathlib import Path
import numpy as np

try:
    import bpy
    from bpy.props import BoolProperty,FloatProperty,IntProperty,PointerProperty
except ImportError:
    bpy=None

ROOT=Path(__file__).resolve().parent
KEY='eigener_gpu_pbf_runtime'
SPACING=.05
STEP=1/180


class GPUModel:
    def __init__(self,spacing=SPACING):
        self.spacing=spacing;self.handle=None
        L=self.lib=ct.CDLL(str(ROOT/'pbf_gpu_filmzero.dll'))
        ptr=ct.c_void_p;fp=ct.POINTER(ct.c_float);ip=ct.POINTER(ct.c_int)
        sig={
            'gpu_error':([],ct.c_char_p),'gpu_create':([ct.c_float,ct.c_char_p],ptr),
            'gpu_destroy':([ptr],None),'gpu_adapter':([ptr],ct.c_char_p),'gpu_count':([ptr],ct.c_int),
            'gpu_advance':([ptr,ct.c_int,ct.c_float,ct.c_int,ct.c_float,ct.c_float,ct.c_float,ct.c_float],ct.c_int),
            'gpu_reset':([ptr],ct.c_int),'gpu_set_state':([ptr,fp,fp,ct.c_int],ct.c_int),
            'gpu_resume_waterfall':([ptr,ct.c_float],ct.c_int),
            'gpu_surface':([ptr,ct.c_float],ct.c_int),
            'gpu_sheetflow':([ptr,ct.c_int,ct.c_float],None),'gpu_flow_metrics':([ptr],fp),'gpu_correct_sheet':([ptr],ct.c_int),
            'gpu_sheets':([ptr,ct.c_int],None),'gpu_resample':([ptr],ct.c_int),
            'gpu_sheet_metrics':([ptr],fp),'gpu_masses':([ptr],fp),'gpu_set_masses':([ptr,fp],ct.c_int),
            'gpu_thinfilm':([ptr,ct.c_int,ct.c_float],None),'gpu_film_shapes':([ptr],fp),
            'gpu_anisotropy':([ptr,ct.c_float],None),'gpu_shapes':([ptr],fp),
            'gpu_positions':([ptr],fp),'gpu_velocities':([ptr],fp),'gpu_radii':([ptr],fp),
            'gpu_metrics':([ptr],fp),'gpu_timings':([ptr],fp),
            'gpu_vertex_count':([ptr],ct.c_int),'gpu_face_count':([ptr],ct.c_int),
            'gpu_vertices':([ptr],fp),'gpu_faces':([ptr],ip),
        }
        for name,(args,result) in sig.items():getattr(L,name).argtypes=args;getattr(L,name).restype=result
        self.handle=L.gpu_create(spacing,os.fsencode(ROOT/'pbf_gpu_sheets.hlsl'))
        if not self.handle:raise RuntimeError(L.gpu_error().decode('utf-8','replace'))
        self.adapter=L.gpu_adapter(self.handle).decode('utf-8')
    def check(self,success):
        if not success:raise RuntimeError(self.lib.gpu_error().decode('utf-8','replace'))
    @property
    def count(self):return self.lib.gpu_count(self.handle)
    def array(self,name,count,dims=None):
        if not count:return np.empty((0,dims) if dims else (0,),dtype=np.int32 if name=='gpu_faces' else np.float32)
        a=np.ctypeslib.as_array(getattr(self.lib,name)(self.handle),shape=(count,))
        return a.reshape(-1,dims) if dims else a
    @property
    def positions(self):return self.array('gpu_positions',self.count*3,3)
    @property
    def velocities(self):return self.array('gpu_velocities',self.count*3,3)
    @property
    def radii(self):return self.array('gpu_radii',self.count)
    @property
    def metrics(self):return self.array('gpu_metrics',8).copy()
    @property
    def timings(self):return self.array('gpu_timings',4).copy()
    def advance(self,steps=6,dt=STEP,iterations=4,viscosity=.015,cohesion=0.,pump=1.,gravity=9.81):
        self.check(self.lib.gpu_advance(self.handle,steps,dt,iterations,viscosity,cohesion,pump,gravity))
    def step(self,dt=STEP,iterations=4,viscosity=.015,cohesion=0.,pump=1.,gravity=9.81):
        self.advance(1,dt,iterations,viscosity,cohesion,pump,gravity)
    def surface(self,resolution=.055,anisotropy=1.,thinfilm=False,thickness=.012):
        self.lib.gpu_thinfilm(self.handle,int(thinfilm),thickness)
        self.lib.gpu_anisotropy(self.handle,anisotropy)
        self.check(self.lib.gpu_surface(self.handle,resolution))
        nv=self.lib.gpu_vertex_count(self.handle);nf=self.lib.gpu_face_count(self.handle)
        return self.array('gpu_vertices',nv*3,3),self.array('gpu_faces',nf*4,4)
    @property
    def shapes(self):
        p=self.lib.gpu_shapes(self.handle)
        if not p:raise RuntimeError(self.lib.gpu_error().decode('utf-8','replace'))
        return np.ctypeslib.as_array(p,shape=(self.count*16,)).reshape(-1,4,4)
    @property
    def film_shapes(self):
        p=self.lib.gpu_film_shapes(self.handle)
        if not p:raise RuntimeError(self.lib.gpu_error().decode('utf-8','replace'))
        return np.ctypeslib.as_array(p,shape=(self.count*16,)).reshape(-1,4,4).copy()
    def sheets(self,enabled=True):self.lib.gpu_sheets(self.handle,int(enabled))
    def sheetflow(self,edge=True,correction=.35):self.lib.gpu_sheetflow(self.handle,int(edge),correction)
    def correct_sheet(self):self.check(self.lib.gpu_correct_sheet(self.handle))
    @property
    def flow_metrics(self):return self.array('gpu_flow_metrics',8).copy()
    def resample(self):self.check(self.lib.gpu_resample(self.handle))
    @property
    def sheet_metrics(self):return self.array('gpu_sheet_metrics',8).copy()
    @property
    def masses(self):return self.array('gpu_masses',self.count).copy()
    def set_masses(self,masses):
        a=np.ascontiguousarray(masses,dtype=np.float32)
        assert len(a)==self.count
        self.check(self.lib.gpu_set_masses(self.handle,a.ctypes.data_as(ct.POINTER(ct.c_float))))
    def set_state(self,positions,velocities=None):
        p=np.ascontiguousarray(positions,dtype=np.float32)
        v=np.zeros_like(p) if velocities is None else np.ascontiguousarray(velocities,dtype=np.float32)
        assert p.ndim==2 and p.shape[1]==3 and p.shape==v.shape
        self.check(self.lib.gpu_set_state(self.handle,p.ctypes.data_as(ct.POINTER(ct.c_float)),v.ctypes.data_as(ct.POINTER(ct.c_float)),len(p)))
    def reset(self):self.check(self.lib.gpu_reset(self.handle))
    def restore_state(self,positions,velocities,masses,simtime):
        self.set_state(positions,velocities);self.set_masses(masses)
        self.check(self.lib.gpu_resume_waterfall(self.handle,simtime))
    def close(self):
        if self.handle:self.lib.gpu_destroy(self.handle);self.handle=None
    def __del__(self):
        if getattr(self,'handle',None):self.close()


if bpy:
    CPU=runpy.run_path(str(ROOT/'wasserfall_pbf.py'))

    class Runtime(CPU['Runtime']):
        def __init__(self,scene):
            self.scene=scene;self.model=GPUModel();self.running=False
            self.callback=self.tick;self.last=time.perf_counter();self.accumulator=0
            self.ms=0;self.ups=0;self.simratio=0;self.error='';self.max_backlog=0
            self.surface_obj=next(o for o in scene.objects if o.get('pbf_surface'))
            self.points_obj=next(o for o in scene.objects if o.get('pbf_points'))
            self.frame=0;self.last_display=None;self.setup_points()

        def setup_points(self):
            mesh=self.points_obj.data
            if len(mesh.vertices)!=self.model.count:
                mesh.clear_geometry();mesh.vertices.add(self.model.count)
            if not mesh.attributes.get('radius'):mesh.attributes.new('radius','FLOAT','POINT')

        def update_meshes(self):
            controls=self.scene.pbf_controls;self.setup_points();mesh=self.points_obj.data
            self.surface_obj.hide_viewport=controls.particles;self.surface_obj.hide_render=controls.particles
            if not controls.particles:
                verts,faces=self.model.surface(controls.voxel,controls.anisotropy if controls.anisotropic else 0,controls.thinfilm,controls.film_thickness);surf=self.surface_obj.data
                surf.clear_geometry();surf.vertices.add(len(verts));surf.vertices.foreach_set('co',verts.ravel())
                surf.loops.add(len(faces)*4);surf.loops.foreach_set('vertex_index',faces.ravel())
                surf.polygons.add(len(faces));surf.polygons.foreach_set('loop_start',np.arange(len(faces),dtype=np.int32)*4)
                surf.polygons.foreach_set('loop_total',np.full(len(faces),4,dtype=np.int32))
                surf.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=bool));surf.update()
            mesh.vertices.foreach_set('co',self.model.positions.ravel())
            radii=np.asarray(self.model.spacing*.34*np.cbrt(self.model.masses),dtype=np.float32) if controls.particles else self.model.radii
            mesh.attributes['radius'].data.foreach_set('value',radii);mesh.update()
            self.last_display=controls.particles

        def advance(self,steps=6):
            c=self.scene.pbf_controls
            self.model.sheets(c.sheets)
            self.model.sheetflow(c.edge,c.correction)
            self.model.advance(steps,iterations=c.iterations,viscosity=c.viscosity,cohesion=c.cohesion,pump=c.pump)
            self.update_meshes()

        def tick(self):
            if not self.running:return None
            try:
                start=time.perf_counter();elapsed=min(.25,start-self.last);self.last=start
                c=self.scene.pbf_controls
                self.accumulator=min(self.accumulator+elapsed*c.speed,.1)
                steps=min(18,int(self.accumulator/STEP))
                if steps:
                    self.model.sheets(c.sheets)
                    self.model.sheetflow(c.edge,c.correction)
                    self.model.advance(steps,iterations=c.iterations,viscosity=c.viscosity,cohesion=c.cohesion,pump=c.pump)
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

    def refresh_display(self,context):
        rt=bpy.app.driver_namespace.get(KEY)
        if rt and rt.scene==context.scene and not rt.running:rt.update_meshes()

    class GPU_PG_controls(bpy.types.PropertyGroup):
        speed:FloatProperty(name='Zeitfaktor',default=1,min=.1,max=1.5)
        iterations:IntProperty(name='Dichte-Iterationen',default=4,min=1,max=8)
        viscosity:FloatProperty(name='Viskositaet',default=.015,min=0,max=.08,precision=3)
        cohesion:FloatProperty(name='Zusammenhalt',description='Kuenstliche Dichte-Zugkorrektur; 0 schaltet den Zug aus',default=0,min=0,max=1)
        pump:FloatProperty(name='Rueckfoerderung',default=1,min=0,max=1.5)
        voxel:FloatProperty(name='Oberflaechenraster',default=.055,min=.035,max=.10,precision=3,subtype='DISTANCE',update=refresh_display)
        particles:BoolProperty(name='Rechenteilchen zeigen',default=False,update=refresh_display)
        sheets:BoolProperty(name='Duenne Filme erhalten',default=True)
        edge:BoolProperty(name='An Kante verfeinern',default=True)
        correction:FloatProperty(name='Positionskorrektur',default=.35,min=0,max=1,precision=2)
        thinfilm:BoolProperty(name='Duenne Filme darstellen',default=True,update=refresh_display)
        film_thickness:FloatProperty(name='Filmdicke',description='Darstellungsdicke des Films; 0 = automatisch aus der Teilchenverteilung',default=.012,min=0,max=.05,precision=3,subtype='DISTANCE',update=refresh_display)
        anisotropic:BoolProperty(name='Yu / Turk im Wasserfall',default=True,update=refresh_display)
        anisotropy:FloatProperty(name='Anisotropie',default=1,min=0,max=1,update=refresh_display)

    class GPU_OT_toggle(bpy.types.Operator):
        bl_idname='gpu_water.toggle';bl_label='Start/Pause'
        def execute(self,context):
            rt=bpy.app.driver_namespace.get(KEY)
            if rt:rt.stop() if rt.running else rt.start()
            return {'FINISHED'}

    class GPU_OT_reset(bpy.types.Operator):
        bl_idname='gpu_water.reset';bl_label='Neu starten'
        def execute(self,context):
            rt=bpy.app.driver_namespace.get(KEY)
            if rt:rt.model.reset();rt.setup_points();rt.advance(6)
            return {'FINISHED'}

    class GPU_OT_step(bpy.types.Operator):
        bl_idname='gpu_water.step';bl_label='Einzelschritt'
        def execute(self,context):
            rt=bpy.app.driver_namespace.get(KEY)
            if rt:rt.stop();rt.advance(1)
            return {'FINISHED'}

    class GPU_PT_panel(bpy.types.Panel):
        bl_label='PBF auf der GPU';bl_idname='GPU_PT_panel'
        bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='GPU Wasser'
        @classmethod
        def poll(cls,context):return bool(context.scene.get('gpu_pbf_demo'))
        def draw(self,context):
            l=self.layout;c=context.scene.pbf_controls;rt=bpy.app.driver_namespace.get(KEY)
            l.operator('gpu_water.toggle',text='Pause' if rt and rt.running else 'Start',icon='PAUSE' if rt and rt.running else 'PLAY')
            row=l.row(align=True);row.operator('gpu_water.reset');row.operator('gpu_water.step')
            for name in ('speed','pump','iterations','viscosity','cohesion'):l.prop(c,name)
            l.separator();l.prop(c,'particles');l.prop(c,'voxel')
            l.prop(c,'sheets')
            column=l.column();column.enabled=c.sheets
            column.prop(c,'edge');column.prop(c,'correction')
            l.prop(c,'anisotropic')
            if c.anisotropic:l.prop(c,'anisotropy')
            l.prop(c,'thinfilm')
            if c.thinfilm:
                l.prop(c,'film_thickness')
                if c.film_thickness==0:l.label(text='Filmdicke: automatisch')
            if rt:
                m=rt.model.metrics;t=rt.model.timings
                l.label(text=f'{rt.model.count:,} Teilchen | adaptiv'.replace(',','.'))
                sm=rt.model.sheet_metrics
                l.label(text=f'Teilungen: {int(sm[1])} | Fusionen: {int(sm[2])}')
                fm=rt.model.flow_metrics
                l.label(text=f'Kante: {int(fm[0])} Verfeinerungen')
                l.label(text=f'Korrektur: max. {fm[2]*1000:.2f} mm')
                l.label(text=f'Masse: {sm[0]:.1f} Pakete')
                l.label(text=f'{rt.ups:.0f} Updates/s | {rt.ms:.1f} ms Arbeit')
                l.label(text=f'GPU Physik: {t[0]:.1f} ms')
                l.label(text=f'GPU Oberflaeche: {t[2]:.1f} ms')
                l.label(text=f'Kompression RMS: {m[0]*100:.1f} %')
                l.label(text=f'Simulations-Tempo: {rt.simratio:.2f}x')
                l.label(text=f'Im Fall: {int(m[4])} | Zeit: {m[6]:.1f} s')
                l.label(text='DirectCompute | Mesh-Uebergabe per CPU')
                if rt.error:l.label(text=rt.error,icon='ERROR')

    CLASSES=(GPU_PG_controls,GPU_OT_toggle,GPU_OT_reset,GPU_OT_step,GPU_PT_panel)


def main():
    if bpy is None:raise RuntimeError('In Blender ausfuehren.')
    previous=bpy.app.driver_namespace.pop(KEY,None)
    if previous:previous.stop();previous.model.close()
    for key in ('eigener_pbf_wasserfall_runtime','echtzeit_wasserfall_runtime'):
        old=bpy.app.driver_namespace.get(key)
        if old:old.stop()
    # GPU variant has its own file/scene; the CPU variant's controls stay in its file.
    if hasattr(bpy.types.Scene,'pbf_controls'):del bpy.types.Scene.pbf_controls
    for cls in reversed(CLASSES):
        old=getattr(bpy.types,cls.__name__,None)
        if old:bpy.utils.unregister_class(old)
    for cls in CLASSES:bpy.utils.register_class(cls)
    bpy.types.Scene.pbf_controls=PointerProperty(type=GPU_PG_controls)
    scene=bpy.context.scene
    if not scene.get('gpu_pbf_demo'):
        scene=CPU['build_scene']();scene.name='Wasserfall - GPU PBF';scene['gpu_pbf_demo']=True
        scene['pbf_demo']=False
    if not scene.get('gpu_point_filter'):
        points=next(o for o in scene.objects if o.get('pbf_points'))
        group=next(m.node_group for m in points.modifiers if m.type=='NODES')
        instance=next(n for n in group.nodes if n.bl_idname=='GeometryNodeInstanceOnPoints')
        radius=next(n for n in group.nodes if n.bl_idname=='GeometryNodeInputNamedAttribute')
        compare=group.nodes.new('FunctionNodeCompare');compare.data_type='FLOAT';compare.operation='GREATER_THAN'
        compare.inputs[1].default_value=.00001
        group.links.new(radius.outputs['Attribute'],compare.inputs[0])
        group.links.new(compare.outputs[0],instance.inputs['Selection'])
        scene['gpu_point_filter']=True
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                area.spaces.active.shading.use_scene_world=True
                area.spaces.active.shading.use_scene_lights=True
    rt=Runtime(scene);bpy.app.driver_namespace[KEY]=rt
    scene.name="Wasserfall - Fluid Sheets"
    rt.advance(12)
    text=bpy.data.texts.get('START_FLUID_SHEETS.py') or bpy.data.texts.new('START_FLUID_SHEETS.py')
    text.from_string("import os, runpy, bpy\nrunpy.run_path(os.path.join(os.path.dirname(bpy.data.filepath), 'wasserfall_fluid_sheets.py'), run_name='__main__')\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='TEXT_EDITOR':area.spaces.active.text=text
    if not bpy.app.background:rt.start()
    print(f'GPU_PBF_READY: {rt.model.count} particles on {rt.model.adapter}',flush=True)
    return rt


if __name__=='__main__':main()
