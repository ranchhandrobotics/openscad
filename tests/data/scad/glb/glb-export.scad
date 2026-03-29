// GLB export test: multiple colored and transparent objects
color([1, 0, 0, 1.0]) translate([-6, 0, 0]) cube(4, center=true);    // red opaque
color([0, 1, 0, 1.0]) translate([ 0, 0, 0]) cube(4, center=true);    // green opaque
color([0, 0, 1, 0.5]) translate([ 6, 0, 0]) cube(4, center=true);    // blue semi-transparent
