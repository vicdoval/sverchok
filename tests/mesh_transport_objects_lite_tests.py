# SPDX-License-Identifier: GPL-3.0-or-later
"""Objects In Lite exposes its existing snapshot without copying."""
import bpy
from mathutils import Matrix
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


class MeshTransportObjectsLiteTests(EmptyTreeTestCase):
    def sink(self,node,name):
        sink = self.tree.nodes.new('NodeReroute')
        connect(self.tree,node,name,sink,sink.inputs[0].name)

    def test_snapshot_and_json(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvObjInLite')
        node.mesh_output_mode = 'BOTH'
        data = {'Vertices': [(0.,0.,0.),(1.,0.,0.),(0.,1.,0.)],
                'Edges': [(0,1),(1,2),(2,0)], 'Polygons': [[0,1,2]],
                'MaterialIdx': [2], 'Matrix': Matrix.Translation((2,3,4))}
        restored = self.tree.nodes.new('SvObjInLite')
        try:
            node.node_dict[hash(node)] = data
            for name in (*data,'Mesh'):
                self.sink(node,name)
            node.process()
            mesh = node.outputs['Mesh'].sv_get()[0]
            for name,component in zip(('Vertices','Edges','Polygons'),(mesh.vertices,mesh.edges,mesh.faces)):
                self.assertIs(component,data[name])
                self.assertIs(component,node.outputs[name].sv_get()[0])
            self.assertEqual(node.outputs['MaterialIdx'].sv_get(),[[2]])
            self.assertEqual(node.outputs['Matrix'].sv_get(),[data['Matrix']])
            payload = {}
            node.save_to_json(payload)
            restored.do_not_add_obj_to_scene = True
            restored.mesh_output_mode = 'MESH'
            self.sink(restored,'Mesh')
            restored.load_from_json(payload,1.0)
            restored.process()
            result = restored.outputs['Mesh'].sv_get()[0]
            self.assertEqual([tuple(v) for v in result.vertices],data['Vertices'])
            self.assertEqual([tuple(e) for e in result.edges],data['Edges'])
            self.assertEqual([list(f) for f in result.faces],data['Polygons'])
        finally:
            node.node_dict.pop(hash(node),None)
            restored.node_dict.pop(hash(restored),None)

    def test_actual_blender_object(self):
        self.tree.sv_process = False
        node = self.tree.nodes.new('SvObjInLite')
        mesh = bpy.data.meshes.new('Mesh transport source')
        mesh.from_pydata([(0,0,0),(1,0,0),(0,1,0)],[],[(0,1,2)])
        obj = bpy.data.objects.new('Mesh transport source',mesh)
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        try:
            node.mesh_output_mode = 'MESH'
            self.sink(node,'Mesh')
            node.dget(obj.name)
            node.process()
            data = node.outputs['Mesh'].sv_get()[0]
            self.assertEqual(len(data.vertices),3)
            self.assertEqual(len(data.edges),3)
            self.assertEqual(data.faces,[[0,1,2]])
        finally:
            node.node_dict.pop(hash(node),None)
            bpy.data.objects.remove(obj,do_unlink=True)
            bpy.data.meshes.remove(mesh)
