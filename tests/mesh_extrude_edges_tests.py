# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
from mathutils import Matrix
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.socket_data import sv_set_socket
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshExtrudeEdgesTests(EmptyTreeTestCase):
    def link_data(self, node, name, data):
        src = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(src.outputs[0], node.inputs[name])
        sv_set_socket(node.inputs[name], data)

    def test_equivalence_and_both_outputs(self):
        self.tree.sv_process = False
        mesh = SvMesh([[0,0,0],[1,0,0]], [[0,1]])
        original = mesh.to_pydata()
        old, native = [self.tree.nodes.new('SvExtrudeEdgesNodeMk2') for _ in range(2)]
        old.mesh_input_mode = old.mesh_output_mode = 'COMPONENTS'
        native.mesh_output_mode = 'BOTH'
        self.assertEqual(native.mesh_input_mode, 'MESH')
        for name, value in zip(('Vertices','Edges','Faces'), original):
            self.link_data(old, name, [value])
        self.link_data(native, 'Mesh', [mesh])
        for node in (old, native):
            self.link_data(node, 'Matrices', [Matrix.Translation((0,0,2))])
            for output in node.outputs:
                if not output.hide:
                    sink = self.tree.nodes.new('NodeReroute')
                    self.tree.links.new(output,sink.inputs[0])
        for backend in ('NUMPY','BMESH'):
            for node in (old,native):
                node.implementation = backend
                node.process()
            result = native.outputs['Mesh'].sv_get()[0]
            self.assertEqual((len(result.vertices),len(result.edges),len(result.faces)),(4,4,1))
            for name in ('Vertices','Edges','Faces','NewVertices','NewEdges','NewFaces','FaceData'):
                np.testing.assert_equal(native.outputs[name].sv_get(),old.outputs[name].sv_get())
            np.testing.assert_allclose(result.vertices,native.outputs['Vertices'].sv_get()[0])
            np.testing.assert_equal(result.edges,native.outputs['Edges'].sv_get()[0])
            self.assertEqual(result.faces.to_list(),[list(f) for f in native.outputs['Faces'].sv_get()[0]])
        self.assertEqual(mesh.to_pydata(), original)
        sv_set_socket(native.inputs['Mesh'], [])
        native.process()
        for out in native.outputs:
            if out.is_linked:
                self.assertEqual(out.sv_get(), [])
