# SPDX-License-Identifier: GPL-3.0-or-later
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.core.update_system import prepare_input_data
from sverchok.core.mesh_socket_conversions import component_for_socket
from sverchok.core.sv_custom_exceptions import ImplicitConversionProhibited
from sverchok.utils.mesh.sv_mesh_core.mesh import SvMesh


class MeshListCompatibilityTests(EmptyTreeTestCase):
    def source(self, data):
        node = self.tree.nodes.new('SvBoxNodeMk2')
        node.outputs['Mesh'].sv_set(data)
        return node.outputs['Mesh']

    def connect(self, source, target):
        self.tree.links.new(source, target)
        prepare_input_data([source], [target])

    def check_leaves(self, actual, expected):
        if isinstance(expected, SvMesh):
            self.assertIs(actual, expected)
        else:
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.check_leaves(a,b)

    def test_collection_operations_preserve_identity(self):
        self.tree.sv_process = False
        a,b,c = [SvMesh([[x,0,0]]) for x in range(3)]
        cases = (
            ('SvListItemNode','Data','Item',{'level':1,'index':1},[a,b,c],[b]),
            ('ListReverseNode','data','data',{'level':1},[a,b,c],[c,b,a]),
            ('ListRepeaterNode','Data','Data',{'level':1,'number':2,'unwrap':True},[a,b],[a,a,b,b]),
            ('SvListSplitNode','Data','Split',{'unwrap':False,'level':0,'split':2},[a,b,c],[[a,b],[c]]),
            ('ListSliceNode','Data','Slice',{'level':0,'start':1,'stop':3},[a,b,c],[b,c]),
            ('MaskListNode','data','dataTrue',{'Level':1},[a,b,c],[a,c]),
        )
        for kind, input_name, output_name, props, data, expected in cases:
            with self.subTest(kind=kind):
                node = self.tree.nodes.new(kind)
                for key,value in props.items():
                    setattr(node,key,value)
                src = self.source(data)
                self.connect(src,node.inputs[input_name])
                node.sv_update()
                sink = self.tree.nodes.new('SvMeshDecomposeNode')
                self.tree.links.new(node.outputs[output_name],sink.inputs['Mesh'])
                node.process()
                result = node.outputs[output_name].sv_get()
                self.check_leaves(result,expected)
                prepare_input_data([node.outputs[output_name]],[sink.inputs['Mesh']])
                self.check_leaves(sink.inputs['Mesh'].sv_get(),expected)

    def test_length_and_numeric_guard(self):
        self.tree.sv_process = False
        a = SvMesh([[0,0,0],[1,0,0]],[[0,1]])
        src = self.source([a,a])
        node = self.tree.nodes.new('ListLengthNode')
        node.level = 0
        self.connect(src,node.inputs['Data'])
        sink = self.tree.nodes.new('NodeReroute')
        self.tree.links.new(node.outputs['Length'],sink.inputs[0])
        node.process()
        self.assertEqual(node.outputs['Length'].sv_get(),[[2]])
        item = self.tree.nodes.new('SvListItemNode')
        self.assertEqual(component_for_socket(item.inputs['Index']),'NONE')
        with self.assertRaises(ImplicitConversionProhibited):
            self.connect(src,item.inputs['Index'])

    def test_list_join_does_not_join_geometry(self):
        self.tree.sv_process = False
        a,b = SvMesh([[0,0,0]]),SvMesh([[1,0,0]])
        node = self.tree.nodes.new('ListJoinNode')
        self.connect(self.source([a]),node.inputs[0])
        node.sv_update()
        self.connect(self.source([b]),node.inputs[1])
        node.sv_update()
        sink = self.tree.nodes.new('SvMeshDecomposeNode')
        self.tree.links.new(node.outputs[0],sink.inputs['Mesh'])
        node.process()
        self.check_leaves(node.outputs[0].sv_get(),[a,b])
