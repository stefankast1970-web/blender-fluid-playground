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
KEY='kontrollierter_filmtest_runtime'
SPACING=.05
STEP=1/180


class GPUModel:
    def __init__(self,spacing=SPACING):
        self.spacing=spacing;self.handle=None
        L=self.lib=ct.CDLL(str(ROOT/'filmtest_gpu.dll'))
        ptr=ct.c_void_p;fp=ct.POINTER(ct.c_float);ip=ct.POINTER(ct.c_int)
        sig={
            'gpu_filmtest':([ptr,ct.c_int],ct.c_int),'gpu_filmtest_data':([ptr],ct.POINTER(ct.c_double)),
            'gpu_error':([],ct.c_char_p),'gpu_create':([ct.c_float,ct.c_char_p],ptr),
            'gpu_destroy':([ptr],None),'gpu_adapter':([ptr],ct.c_char_p),'gpu_count':([ptr],ct.c_int),
            'gpu_advance':([ptr,ct.c_int,ct.c_float,ct.c_int,ct.c_float,ct.c_float,ct.c_float,ct.c_float],ct.c_int),
            'gpu_reset':([ptr],ct.c_int),'gpu_set_state':([ptr,fp,fp,ct.c_int],ct.c_int),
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
        self.handle=L.gpu_create(spacing,os.fsencode(ROOT/'filmtest_gpu.hlsl'))
        if not self.handle:raise RuntimeError(L.gpu_error().decode('utf-8','replace'))
        self.adapter=L.gpu_adapter(self.handle).decode('utf-8')
    def filmtest(self,refined=False):self.check(self.lib.gpu_filmtest(self.handle,int(refined)))
    @property
    def test_data(self):return np.ctypeslib.as_array(self.lib.gpu_filmtest_data(self.handle),shape=(100,)).copy()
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
    def advance(self,steps=6,dt=STEP,iterations=4,viscosity=.015,cohesion=.5,pump=1.,gravity=9.81):
        self.check(self.lib.gpu_advance(self.handle,steps,dt,iterations,viscosity,cohesion,pump,gravity))
    def step(self,dt=STEP,iterations=4,viscosity=.015,cohesion=.5,pump=1.,gravity=9.81):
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
    def close(self):
        if self.handle:self.lib.gpu_destroy(self.handle);self.handle=None
    def __del__(self):
        if getattr(self,'handle',None):self.close()


# Four identical physical sources. Only solver/cohesion/sampling differ.
CASES=(('Fallbewegung',False,0,0.,0.),('PBF / Zusammenhalt',False,4,.015,.5),
       ('PBF / ohne Zug',False,4,.015,0.),('PBF / feiner',True,4,.015,.5))

if bpy:
    import math
    from mathutils import Vector

    def material(name,color,emission=False):
        m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True
        bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*color,1)
        bs.inputs['Roughness'].default_value=.38
        if emission:
            bs.inputs['Emission Color'].default_value=(*color,1);bs.inputs['Emission Strength'].default_value=1
        return m

    def text_obj(scene,name,body,position,size,mat):
        curve=bpy.data.curves.new(name,'FONT');curve.body=body;curve.size=size
        obj=bpy.data.objects.new(name,curve);scene.collection.objects.link(obj)
        obj.location=position;obj.rotation_euler=(math.pi/2,0,0);curve.materials.append(mat)
        return obj

    def line(scene,name,a,b,mat,radius=.006):
        curve=bpy.data.curves.new(name,'CURVE');curve.dimensions='3D';curve.bevel_depth=radius;curve.bevel_resolution=0
        sp=curve.splines.new('POLY');sp.points.add(1)
        sp.points[0].co=(*a,1);sp.points[1].co=(*b,1)
        obj=bpy.data.objects.new(name,curve);scene.collection.objects.link(obj);curve.materials.append(mat)

    def points_obj(scene,index,mat):
        mesh=bpy.data.meshes.new(f'Messpunkte {index}');obj=bpy.data.objects.new(mesh.name,mesh);scene.collection.objects.link(obj)
        group=bpy.data.node_groups.new(f'Messpunkte Darstellung {index}','GeometryNodeTree')
        group.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
        group.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
        n=group.nodes;links=group.links;inp=n.new('NodeGroupInput');out=n.new('NodeGroupOutput')
        ico=n.new('GeometryNodeMeshIcoSphere');ico.inputs['Radius'].default_value=1;ico.inputs['Subdivisions'].default_value=1
        setmat=n.new('GeometryNodeSetMaterial');setmat.inputs['Material'].default_value=mat;links.new(ico.outputs['Mesh'],setmat.inputs['Geometry'])
        radius=n.new('GeometryNodeInputNamedAttribute');radius.data_type='FLOAT';radius.inputs['Name'].default_value='radius'
        inst=n.new('GeometryNodeInstanceOnPoints');links.new(inp.outputs['Geometry'],inst.inputs['Points'])
        links.new(setmat.outputs['Geometry'],inst.inputs['Instance']);links.new(radius.outputs['Attribute'],inst.inputs['Scale']);links.new(inst.outputs['Instances'],out.inputs['Geometry'])
        obj.modifiers.new('Messpunkte','NODES').node_group=group
        return obj

    def build_scene():
        scene=bpy.data.scenes.new('Wasserfilm - kontrollierter Test');bpy.context.window.scene=scene
        scene['controlled_filmtest']=True
        try:scene.render.engine='BLENDER_EEVEE_NEXT'
        except TypeError:scene.render.engine='BLENDER_EEVEE'
        scene.render.resolution_x=2000;scene.render.resolution_y=1100;scene.render.resolution_percentage=100
        scene.world=bpy.data.worlds.new('Filmtest Hintergrund');scene.world.use_nodes=True
        scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.014,.022,.038,1)
        scene.world.node_tree.nodes['Background'].inputs[1].default_value=.4
        blue=material('Messpunkte - blau',(.07,.52,.9),True);white=material('Text hell',(.74,.85,.96),True)
        muted=material('Messlinien',(.08,.2,.29),True);accent=material('Quelle',(.12,.75,.66),True)
        text_obj(scene,'Titel','KONSTANTER MASSENSTROM',(-5.1,-1.05,5.08),.29,white)
        text_obj(scene,'Untertitel','Je 270 kg/s | Quelle: 2 m x 15 cm | Start: 0,9 m/s | dt: 1/180 s',(-5.1,-1.05,4.76),.155,white)
        for i,case in enumerate(CASES):
            offset=(i-1.5)*2.7
            obj=points_obj(scene,i,blue);obj.location.x=offset;obj['film_points']=i
            mesh=bpy.data.meshes.new(f'Filmoberflaeche {i}');surf=bpy.data.objects.new(mesh.name,mesh);scene.collection.objects.link(surf)
            surf.location.x=offset;surf['film_surface']=i;mesh.materials.append(blue);surf.hide_render=surf.hide_viewport=True
            text_obj(scene,f'Falltitel {i}',case[0],(offset-1.02,-1.05,4.45),.17,white)
            text_obj(scene,f'Falluntertitel {i}','48 Pakete/Schritt' if case[1] else '12 Pakete/Schritt',(offset-1.02,-1.05,4.25),.12,accent)
            line(scene,f'Quelle {i}',(offset-1,-.77,4.2),(offset+1,-.77,4.2),accent,.012)
            for z in (4,3,2,1):
                line(scene,f'Messlinie {i} {z}',(offset-1.08,-.7,z),(offset+1.08,-.7,z),muted,.004)
            label=text_obj(scene,f'Messwert {i}','',(offset-1.02,-1.05,.17),.125,white);label['film_label']=i
        text_obj(scene,'Hinweis','Messpunkte sind Abtastungen, keine echten Tropfengroessen. Offener Ablauf bei z = 0,5 m.',(-5.1,-1.05,-.15),.14,white)
        camdata=bpy.data.cameras.new('Vergleichskamera');cam=bpy.data.objects.new(camdata.name,camdata);scene.collection.objects.link(cam)
        cam.location=(0,-18,2.52);cam.rotation_euler=(Vector((0,-.8,2.52))-cam.location).to_track_quat('-Z','Y').to_euler()
        camdata.type='ORTHO';camdata.ortho_scale=11.2;scene.camera=cam
        scene.view_settings.view_transform='Standard'
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type=='VIEW_3D':
                    sp=area.spaces.active;sp.region_3d.view_perspective='CAMERA';sp.overlay.show_overlays=False
                    sp.shading.type='MATERIAL';sp.shading.use_scene_world=True;sp.shading.use_scene_lights=True
                    sp.show_region_ui=True
        return scene

    class FilmRuntime:
        def __init__(self,scene):
            self.scene=scene;self.models=[];self.running=False;self.callback=self.tick;self.error='';self.ms=0;self.acc=0;self.last=time.perf_counter();self.history=[]
            self.points=[next(o for o in scene.objects if o.get('film_points',-1)==i) for i in range(4)]
            self.surfaces=[next(o for o in scene.objects if o.get('film_surface',-1)==i) for i in range(4)]
            self.labels=[next(o for o in scene.objects if o.get('film_label',-1)==i) for i in range(4)]
            for _,fine,*_ in CASES:
                model=GPUModel();model.filmtest(fine);self.models.append(model)
        def stop(self):
            self.running=False
            if bpy.app.timers.is_registered(self.callback):bpy.app.timers.unregister(self.callback)
        def start(self):
            self.last=time.perf_counter();self.acc=0;self.running=True
            if not bpy.app.timers.is_registered(self.callback):bpy.app.timers.register(self.callback,first_interval=.02)
        def close(self):
            self.stop()
            for model in self.models:model.close()
        def advance(self,steps=6,draw=True):
            begin=time.perf_counter()
            for model,case in zip(self.models,CASES):model.advance(steps,iterations=case[2],viscosity=case[3],cohesion=case[4],pump=0)
            self.history.append((self.models[0].test_data[95],np.array([g.test_data[:88].reshape(4,22).sum(axis=1) for g in self.models])))
            while len(self.history)>2 and self.history[1][0]<self.history[-1][0]-1:self.history.pop(0)
            if draw:self.update()
            self.ms=(time.perf_counter()-begin)*1000
        def update(self):
            surface=self.scene.filmtest_controls.surface
            flux=None
            if len(self.history)>1:
                a,b=self.history[0],self.history[-1];flux=(b[1]-a[1])/(b[0]-a[0])
            for i,model in enumerate(self.models):
                mesh=self.points[i].data
                if len(mesh.vertices)!=model.count:
                    mesh.clear_geometry();mesh.vertices.add(model.count)
                if not mesh.attributes.get('radius'):mesh.attributes.new('radius','FLOAT','POINT')
                mesh.vertices.foreach_set('co',model.positions.ravel())
                mesh.attributes['radius'].data.foreach_set('value',.011*np.cbrt(model.masses));mesh.update()
                self.points[i].hide_viewport=self.points[i].hide_render=surface
                self.surfaces[i].hide_viewport=self.surfaces[i].hide_render=not surface
                if surface:
                    v,f=model.surface(.055,thinfilm=True);sm=self.surfaces[i].data;sm.clear_geometry();sm.from_pydata(v.tolist(),[],f.tolist());sm.update()
                q=flux[i,3] if flux is not None else 0
                self.labels[i].data.body=f'{model.count:,} Messpunkte | t = {model.test_data[95]:.1f} s\nQuelle: 270 kg/s | z=1 m: {q:.1f} kg/s'.replace(',','.')
            for area in bpy.context.screen.areas if bpy.context.screen else []:area.tag_redraw()
        def tick(self):
            if not self.running:return None
            try:
                now=time.perf_counter();self.acc+=min(now-self.last,.1);self.last=now
                steps=min(18,int(self.acc/STEP))
                if steps:self.acc-=steps*STEP;self.advance(steps)
                return .02
            except Exception as e:self.error=str(e);self.running=False;print('FILMTEST ERROR',e,flush=True);return None
        def reset(self):
            for model,case in zip(self.models,CASES):model.filmtest(case[1])
            self.history=[];self.acc=0;self.last=time.perf_counter();self.advance(1)

    def redraw(self,context):
        rt=bpy.app.driver_namespace.get(KEY)
        if rt:rt.update()
    class FILM_PG_controls(bpy.types.PropertyGroup):
        surface:BoolProperty(name='Oberflaeche (langsamer)',default=False,update=redraw)
    class FILM_OT_toggle(bpy.types.Operator):
        bl_idname='filmtest.toggle';bl_label='Start / Pause'
        def execute(self,context):
            rt=bpy.app.driver_namespace[KEY]
            if rt.running:rt.stop()
            else:rt.start()
            return {'FINISHED'}
    class FILM_OT_reset(bpy.types.Operator):
        bl_idname='filmtest.reset';bl_label='Neustart'
        def execute(self,context):bpy.app.driver_namespace[KEY].reset();return {'FINISHED'}
    class FILM_OT_step(bpy.types.Operator):
        bl_idname='filmtest.step';bl_label='Einzelschritt'
        def execute(self,context):
            rt=bpy.app.driver_namespace[KEY];rt.stop();rt.advance(1);return {'FINISHED'}
    class FILM_PT_panel(bpy.types.Panel):
        bl_label='Kontrollierter Filmtest';bl_idname='FILM_PT_panel';bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='Filmtest'
        @classmethod
        def poll(cls,context):return bool(context.scene.get('controlled_filmtest'))
        def draw(self,context):
            l=self.layout;rt=bpy.app.driver_namespace.get(KEY)
            if not rt:l.label(text='START_FILMTEST.py ausfuehren');return
            l.operator('filmtest.toggle',text='Pause' if rt.running else 'Start',icon='PAUSE' if rt.running else 'PLAY')
            row=l.row(align=True);row.operator('filmtest.reset');row.operator('filmtest.step')
            l.prop(context.scene.filmtest_controls,'surface');l.separator()
            l.label(text='Je Quelle: 270 kg/s');l.label(text='Pro Schritt: 1,5 kg');l.label(text='Physik: 180 Schritte/s')
            l.label(text='Messhoehen: 4 / 3 / 2 / 1 m');l.label(text=f'Update: {rt.ms:.1f} ms')
            l.label(text=rt.models[0].adapter);l.label(text='Massenstrom unten: gleitend 1 s')
            if rt.error:l.label(text=rt.error,icon='ERROR')
    CLASSES=(FILM_PG_controls,FILM_OT_toggle,FILM_OT_reset,FILM_OT_step,FILM_PT_panel)


def main():
    if bpy is None:raise RuntimeError('In Blender ausfuehren.')
    old=bpy.app.driver_namespace.pop(KEY,None)
    if old:old.close()
    for key in ('eigener_gpu_pbf_runtime','eigener_pbf_wasserfall_runtime','echtzeit_wasserfall_runtime'):
        old=bpy.app.driver_namespace.get(key)
        if old:old.stop()
    if hasattr(bpy.types.Scene,'filmtest_controls'):del bpy.types.Scene.filmtest_controls
    for cls in reversed(CLASSES):
        old=getattr(bpy.types,cls.__name__,None)
        if old:bpy.utils.unregister_class(old)
    for cls in CLASSES:bpy.utils.register_class(cls)
    bpy.types.Scene.filmtest_controls=PointerProperty(type=FILM_PG_controls)
    scene=bpy.context.scene
    if not scene.get('controlled_filmtest'):scene=build_scene()
    rt=FilmRuntime(scene);bpy.app.driver_namespace[KEY]=rt
    if hasattr(scene.eevee,'use_taa_reprojection'):scene.eevee.use_taa_reprojection=False
    for screen in bpy.data.screens:
        if screen.name=='Layout':
            for area in screen.areas:
                if area.type=='VIEW_3D':
                    area.spaces.active.region_3d.view_camera_zoom=12
                    area.spaces.active.region_3d.view_camera_offset=(.025,0)
    for _ in range(60):rt.advance(6,draw=False)
    rt.update()
    text=bpy.data.texts.get('START_FILMTEST.py') or bpy.data.texts.new('START_FILMTEST.py')
    text.from_string("import bpy, os, runpy\nrunpy.run_path(os.path.join(os.path.dirname(bpy.data.filepath), 'wasserfilm_test.py'), run_name='__main__')\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='TEXT_EDITOR':area.spaces.active.text=text
    if not bpy.app.background:rt.start()
    print('FILMTEST_READY',bpy.app.version_string,[g.count for g in rt.models],flush=True)
    return rt

if __name__=='__main__':main()

