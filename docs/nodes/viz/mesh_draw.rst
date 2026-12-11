Mesh Draw
=========

Functionality
-------------

Display Mesh values in the 3D viewport without creating Blender objects.
Mesh Draw shares the Viewer Draw MK5 rendering code and shaders. Viewer
Draw remains the generic component and matrix preview node.

Inputs
------

* **Mesh**: one or more Mesh objects, including nested groups.
* **Data**: values per object in the selected domain. A single group may
  broadcast to all meshes, otherwise supply one group per mesh in
  depth-first order. Within each group, one value broadcasts or the count
  must exactly match the number of domain elements.
* **Mask**: optional Boolean data in Scalar, Boolean and Color modes,
  with the same matching rules. False
  elements use the Masked colour; they are not removed from the mesh.
* **Matrix**: optional one transform for all meshes or one per mesh.
  This first version does not expand one mesh to multiple instances.

Domains and display
-------------------

Object colours apply to the entire object. Vertex colours are interpolated
over edges and polygons. Edge colours refer to explicit Mesh edges; no
edges are inferred from polygons. Face colours refer to original polygons
and remain constant over their rendered triangles.

Uniform displays geometry alone. Scalar maps numbers between Low and
High colours, with an automatic global range across finite unmasked data
or a manual range. Constant ranges use the midpoint, and nonfinite
values use the Invalid colour. Boolean maps False/True (or 0/1) to two
colours. Color accepts RGB or RGBA rows.

Choose which components to display using V, E and F. Enable V to preview
point-only meshes. Flat shading preserves analytical colours; Facet and
Smooth shading provide shape cues.

Example
-------

Connect Plane's Mesh output to Mesh Draw. For a face scalar example,
connect one numeric value per polygon (for example from a separate
analysis node) to Data, select Face and Scalar, and enable F. No attributes are stored in the mesh itself.

Limitations
-----------

This version supports external scalar, Boolean and colour data only.
Vectors, text, categorical palettes, legends, corner-domain values and
stored named attributes are future extensions. It does not bake objects.
Indices must already refer to valid mesh vertices.
