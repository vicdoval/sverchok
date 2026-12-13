Export G-code
=============

Functionality
-------------

Build a preview of a filament printing path and export it as G-code.
The node emits absolute XYZ and E positions and resets E with ``G92 E0``.
Use Start code appropriate for the printer, including the required positioning
and extrusion modes. The preview covers the generated moves only.

Exporting
---------

* **File** selects the destination. The node appends ``.gcode`` if needed.
  With an empty path it uses the saved Blender project's name and directory.
  For an unsaved project, choose an absolute file path.
* **Export G-code** writes the file even when all outputs are disconnected.
  The node replaces the destination only after successfully closing a temporary
  file in the same directory. Invalid data or missing text blocks abort export.
* **Auto Export** is off by default, including for existing nodes. Recalculating
  now updates the preview without writing a file. Enable this option to restore
  automatic replacement on every evaluation.
* **Start** and **End** select optional Blender text blocks to insert before
  and after the generated moves.

Inputs
------

* **Vertices** takes one or more ordered paths. Empty paths are skipped.
  A single point can position the tool but cannot close a path by itself.
* **Layer Height** sets the thickness of the deposited material.
* **Flow Mult** multiplies the extrusion amount. Use **Print** to change speed.

For height and flow, leave a socket disconnected to use its property, or supply
one value for all paths (``[[1.0]]``), one row per path (``[[1.0], [0.8]]``),
or one value per vertex in each row (``[[1.0, 0.9], [0.8, 0.7, 0.6]]``).
A single row can be shared by paths of the same length. Each segment uses
the values at its destination, including the first vertex when closing.
Mismatched row counts and lengths are errors. Extra parameter rows never
duplicate geometry.

Motion
------

* **Continuous** follows input order and extrudes across the connection
  from the end of one path to the beginning of the next.
* **Retraction** retracts by **Retraction**, lifts by **Z Hop** above the
  highest Z seen so far (including the next start), travels horizontally,
  descends and adds **Preload** before resuming printing.
* **Sort Layers (z)** orders paths by increasing mean Z, keeping the matching
  height and flow rows. Paths with equal mean Z retain their input order.
* **Close Shapes** returns to the first vertex of each open path.
  Sorting and closing apply only in Retraction mode.
* **Print**, **Z Lift** and **Travel** set the feed rates (F) for printing,
  vertical moves and horizontal travel respectively.
* **Scale** multiplies XYZ coordinates before measuring distances.
  For example, use 1000 to convert metres to millimetres. Layer height,
  nozzle and filament dimensions and retraction settings are already in
  output units.

Extrusion
---------

**Filament** is the positive filament diameter. The amount extruded is
the segment length times the selected section area and flow multiplier,
divided by the filament cross-sectional area.

* **Square** uses layer height times **Nozzle** width.
* **Circle** uses a circle with diameter equal to the layer height.
* **Both** adds these two areas.

Outputs
-------

* **Info** reports deposited filament length, deposited volume and printed
  path length. Travel, retraction and preload are excluded from these totals.
* **Vertices** contains the scaled preview points, including lifts and travel.
* **Printed Edges** and **Travel Edges** index the same vertex sequence.
  Either edge output works independently of the Vertices connection.

Example of usage
----------------

.. image:: https://user-images.githubusercontent.com/5783432/113355242-1f2ef980-9349-11eb-8467-b9be96c9cca3.png
  :alt: Gcode.PNG
