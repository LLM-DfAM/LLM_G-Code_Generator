// Parametric single-layer involute spur-gear template for OpenSCAD.
// Requires the standard MCAD library bundled with OpenSCAD.

use <MCAD/involute_gears.scad>;

// Design variables (overridden per sample during batch generation)
p_module = 1.20;          // Gear module m (mm), dataset range: [0.60, 1.20]
p_teeth_count = 19;       // Number of teeth z, dataset range: [14, 19]
p_bore_diameter = 6.29;   // Central bore diameter d (mm), dataset range: [4.00, 10.00]

// Fixed geometry parameters
p_face_width = 0.20;      // Single-layer extrusion height (mm)
p_pressure_angle = 20;    // Standard involute pressure angle (degrees)

// MCAD/involute_gears.scad expects circular pitch in degrees-equivalent units: m * 180
p_circular_pitch = p_module * 180;

// Curve discretization smoothness
$fn = 50;

gear(
    number_of_teeth = p_teeth_count,
    circular_pitch = p_circular_pitch,
    pressure_angle = p_pressure_angle,
    bore_diameter = p_bore_diameter,
    gear_thickness = p_face_width,
    rim_thickness = p_face_width,
    hub_thickness = 0,
    hub_diameter = p_bore_diameter
);
