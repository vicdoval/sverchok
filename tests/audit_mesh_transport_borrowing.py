# SPDX-License-Identifier: GPL-3.0-or-later
"""Test-only audit of the borrowed Mesh contract.

Run the transport regression suite with snapshots of every borrowed
component. No instrumentation is installed in normal node evaluation.
"""
import copy
import os
from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np
from sverchok.core.sockets import SvMeshSocket
from sverchok.utils.mesh.mesh_transport import iter_meshes
from sverchok.utils.testing import get_tests_path
from sverchok import old_nodes


def assert_unchanged(actual, expected):
    if isinstance(expected, np.ndarray):
        if not isinstance(actual, np.ndarray) or actual.dtype != expected.dtype:
            raise AssertionError('array representation changed')
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise AssertionError('component sequence type or length changed')
        for a,b in zip(actual,expected):
            assert_unchanged(a,b)
    else:
        np.testing.assert_equal(actual,expected)


class BorrowAudit:
    def __init__(self):
        self.snapshots = {}
        self.reads = Counter()
        self.test = None

    def begin(self,test):
        self.snapshots.clear()
        self.test = test.id()
        test.addCleanup(self.verify)

    def capture(self,socket,data):
        label = f'{socket.node.bl_idname}.{socket.name}'
        self.reads[label] += 1
        for mesh in iter_meshes(data):
            for name in ('vertices','edges','faces'):
                value = getattr(mesh,name)
                key = id(value)
                if key not in self.snapshots:
                    self.snapshots[key] = (value,copy.deepcopy(value),[f'{label}.{name}'])
                elif f'{label}.{name}' not in self.snapshots[key][2]:
                    self.snapshots[key][2].append(f'{label}.{name}')

    def verify(self):
        try:
            for value,before,labels in self.snapshots.values():
                try:
                    assert_unchanged(value,before)
                except AssertionError as error:
                    raise AssertionError(f'Borrowed component mutated in {self.test}; '
                                         f'consumers: {", ".join(labels)}') from error
        finally:
            self.snapshots.clear()


def main():
    audit = BorrowAudit()
    original = SvMeshSocket.sv_get

    def audited(socket,default=...,deepcopy=True):
        data = original(socket,default=default,deepcopy=deepcopy)
        if not socket.is_output and not deepcopy and data is not default:
            audit.capture(socket,data)
        return data

    class Result(unittest.TextTestResult):
        def startTest(self,test):
            super().startTest(test)
            audit.begin(test)

    old_nodes.register_all()
    suite = unittest.TestLoader().discover(get_tests_path(),pattern=os.environ.get('MESH_TRANSPORT_AUDIT_PATTERN','mesh_transport*_tests.py'))
    with patch.object(SvMeshSocket,'sv_get',audited):
        result = unittest.TextTestRunner(verbosity=2,resultclass=Result).run(suite)
    for label,count in sorted(audit.reads.items()):
        print('MESH_BORROW_AUDIT',label,count,flush=True)
    print('MESH_BORROW_AUDIT_SUMMARY',dict(tests=result.testsRun,
          consumers=len(audit.reads),reads=sum(audit.reads.values())),flush=True)
    if os.environ.get('MESH_TRANSPORT_REQUIRE_MANIFOLD') == '1':
        if not any(label.startswith('SvManifoldBooleanNode.') for label in audit.reads):
            raise RuntimeError('No borrowed reads from the installed Manifold backend')
    if not result.wasSuccessful() or not audit.reads:
        raise RuntimeError('Borrow audit failed or did not observe Mesh reads')


if __name__ == '__main__':
    main()
