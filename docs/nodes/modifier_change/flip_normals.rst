Flip Normals
============

.. image:: https://user-images.githubusercontent.com/14288520/200042863-38f3a2ed-98e0-40b4-9378-1bfd582dcb89.png
  :target: https://user-images.githubusercontent.com/14288520/200042863-38f3a2ed-98e0-40b4-9378-1bfd582dcb89.png

This node offers the usual normal recalculation features, but when all faces are disjoint islands this node will attempt to flip all faces towards the same direction. 

In the scenario where you present the node with only disjoint faces, it expects that you are passing it faces on the same plane (like X,Y).

Mesh Socket (experimental)
--------------------------

Geometry Input supports Components or Mesh; Geometry Output supports
Components, Mesh or Both. Both paths use the same geometry algorithm.
The development branch starts new nodes in Mesh mode. Other inputs and
outputs remain independent.
