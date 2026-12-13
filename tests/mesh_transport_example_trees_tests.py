# SPDX-License-Identifier: GPL-3.0-or-later
"""Real linked examples, evaluated after JSON import and with mute routing."""
import json
from pathlib import Path
import bpy
import numpy as np
from sverchok.core.update_system import SearchTree
from sverchok.utils.sv_json_export import JSONExporter
from sverchok.utils.sv_json_import import JSONImporter
from sverchok.utils.testing import EmptyTreeTestCase
from sverchok.tests.mesh_transport_tests import connect


def make(tree,kind,name,x,y,*,input_mode=None,output_mode=None):
    node = tree.nodes.new(kind)
    node.name = name
    node.label = name
    node.location = (x,y)
    node.width = 180
    if input_mode:
        node.mesh_input_mode = input_mode
    if output_mode:
        node.mesh_output_mode = output_mode
    return node


def viewer(tree,name,x,y,native):
    node = make(tree,'SvMeshViewer',name,x,y,
                input_mode='MESH' if native else 'COMPONENTS')
    node.fast_mesh_update = False
    node.show_wireframe = True
    return node


def bevel_example(tree):
    """The two branches share input topology but generate distinct objects."""
    tree.sv_process = False
    box = make(tree,'SvBoxNodeMk2','Source box',0,0,output_mode='BOTH')
    box.correct_output = 'FLAT'
    move = make(tree,'SvMoveNodeMk3','Translate without copying topology',240,0,
                input_mode='MESH',output_mode='MESH')
    move.movement_vectors = (2.5,0,0)
    bevel = make(tree,'SvBevelNodeMK2','Bevel moved box',490,0,
                 input_mode='MESH',output_mode='MESH')
    bevel.offset_amounts = 0.1
    bevel.vertexOnly = False
    result = viewer(tree,'Bevel result',740,0,True)
    reference = viewer(tree,'Original components',490,-330,False)
    connect(tree,box,'Mesh',move,'Mesh')
    connect(tree,move,'Mesh',bevel,'Mesh')
    connect(tree,bevel,'Mesh',result,'Mesh')
    for src,dst in zip(('Vers','Edgs','Pols'),('vertices','edges','faces')):
        connect(tree,box,src,reference,dst)


def hybrid_example(tree):
    """Explicit representation boundaries plus a shared native branch."""
    tree.sv_process = False
    plane = make(tree,'SvPlaneNodeMk3','Source grid',0,0,output_mode='MESH')
    plane.numx = plane.numy = 5
    sub = make(tree,'SvSubdivideNodeMK2','Subdivide',240,0,
               input_mode='MESH',output_mode='MESH')
    decompose = make(tree,'SvMeshDecomposeNode','To components',490,0)
    flip = make(tree,'SvFlipNormalsNode','Flip face orientation',730,0)
    flip.selected_mode = 'mask'
    flip.reverse = True
    compose = make(tree,'SvMeshComposeNode','Back to Mesh',970,0)
    result = viewer(tree,'Flipped grid',1210,0,True)
    move = make(tree,'SvMoveNodeMk3','Offset original branch',490,-350,
                input_mode='MESH',output_mode='MESH')
    move.movement_vectors = (0,0,1.5)
    reference = viewer(tree,'Original orientation',970,-350,True)
    connect(tree,plane,'Mesh',sub,'Mesh')
    connect(tree,sub,'Mesh',decompose,'Mesh')
    connect(tree,sub,'Mesh',move,'Mesh')
    connect(tree,move,'Mesh',reference,'Mesh')
    for src,dst in zip(('Vertices','Edges','Faces'),('Vertices','Edges','Polygons')):
        connect(tree,decompose,src,flip,dst)
        connect(tree,flip,dst,compose,src)
    connect(tree,compose,'Mesh',result,'Mesh')


EXAMPLES = {
    'Mesh transport - Bevel and legacy viewer': bevel_example,
    'Mesh transport - Compose and Decompose': hybrid_example,
}


def evaluate(tree):
    search = SearchTree(tree)
    for node in search.sort_nodes(set(tree.nodes)):
        search.update_node(node,suppress=False)
    return search


def assert_valid_mesh(test,mesh):
    test.assertGreater(len(mesh.vertices),0)
    for row in (*mesh.edges,*mesh.faces):
        test.assertTrue(all(0 <= j < len(mesh.vertices) for j in row))


class MeshTransportExampleTreesTests(EmptyTreeTestCase):
    def verify_bevel(self,tree):
        box,move,bevel = (tree.nodes[n] for n in ('Source box',
                              'Translate without copying topology','Bevel moved box'))
        original = box.outputs['Mesh'].sv_get()[0]
        moved = move.outputs['Mesh'].sv_get()[0]
        self.assertIs(original.edges,moved.edges)
        self.assertIs(original.faces,moved.faces)
        np.testing.assert_allclose(moved.vertices,np.asarray(original.vertices)+[2.5,0,0])
        b = bevel.outputs['Mesh'].sv_get()[0]
        self.assertGreater(len(b.vertices),len(original.vertices))
        assert_valid_mesh(self,b)
        for name,expected in (('Bevel result',b),('Original components',original)):
            obj = tree.nodes[name].outputs['Objects'].sv_get()[0]
            self.assertEqual(len(obj.data.vertices),len(expected.vertices))
            self.assertEqual(len(obj.data.polygons),len(expected.faces))

    def verify_hybrid(self,tree):
        sub = tree.nodes['Subdivide'].outputs['Mesh'].sv_get()[0]
        flipped = tree.nodes['Back to Mesh'].outputs['Mesh'].sv_get()[0]
        moved = tree.nodes['Offset original branch'].outputs['Mesh'].sv_get()[0]
        self.assertIs(sub.edges,moved.edges)
        self.assertIs(sub.faces,moved.faces)
        np.testing.assert_allclose(moved.vertices,np.asarray(sub.vertices)+[0,0,1.5])
        self.assertEqual([list(f) for f in flipped.faces],
                         [list(reversed(f)) for f in sub.faces])
        assert_valid_mesh(self,flipped)
        for name,expected in (('Flipped grid',flipped),('Original orientation',moved)):
            obj = tree.nodes[name].outputs['Objects'].sv_get()[0]
            self.assertEqual(len(obj.data.vertices),len(expected.vertices))
            self.assertEqual(len(obj.data.polygons),len(expected.faces))

    def test_imported_examples(self):
        for i,(name,builder) in enumerate(EXAMPLES.items()):
            with self.temporary_node_tree('Export example '+str(i)) as source:
                builder(source)
                payload = json.loads(json.dumps(JSONExporter.get_tree_structure(source)))
            with self.temporary_node_tree('Import example '+str(i)) as restored:
                importer = JSONImporter(payload)
                importer.import_into_tree(restored,print_log=False)
                self.assertFalse(importer.has_fails,importer.fail_massage)
                evaluate(restored)
                (self.verify_bevel if i==0 else self.verify_hybrid)(restored)

    def test_catalogue_examples(self):
        import sverchok
        folder = Path(sverchok.__file__).parent / 'json_examples' / 'Introduction'
        for i,name in enumerate(EXAMPLES):
            with self.temporary_node_tree('Catalogue Mesh example '+str(i)) as tree:
                importer = JSONImporter.init_from_path(str(folder/(name+'.json')))
                importer.import_into_tree(tree,print_log=False)
                self.assertFalse(importer.has_fails,importer.fail_massage)
                evaluate(tree)
                (self.verify_bevel if i==0 else self.verify_hybrid)(tree)

    def test_real_muted_native_branch(self):
        bevel_example(self.tree)
        evaluate(self.tree)
        self.verify_bevel(self.tree)
        box = self.tree.nodes['Source box']
        move = self.tree.nodes['Translate without copying topology']
        bevel = self.tree.nodes['Bevel moved box']
        move.mute = True
        search = evaluate(self.tree)
        self.assertEqual(search.socket_from_input(bevel.inputs['Mesh']),box.outputs['Mesh'])
        self.assertIs(bevel.inputs['Mesh'].sv_get(deepcopy=False)[0],box.outputs['Mesh'].sv_get()[0])
        move.mute = False
        evaluate(self.tree)
        self.verify_bevel(self.tree)


def export_examples(folder):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    for name,builder in EXAMPLES.items():
        tree = bpy.data.node_groups.new(name,'SverchCustomTreeType')
        try:
            builder(tree)
            payload = JSONExporter.get_tree_structure(tree)
            (folder/(name+'.json')).write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
        finally:
            bpy.data.node_groups.remove(tree)
