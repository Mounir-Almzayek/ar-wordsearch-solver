# Coordinate system — shared proposal

- F: original camera/video pixel coordinates (x,y), origin top left, x right, y down, before display mirroring.
- D: resized detection image, same axes. sx = Wd/Wf and sy = Hd/Hf. F→D: (x*sx,y*sy); D→F divides by actual scale. Record resize convention and test subpixel mapping.
- G: rectified canonical grid. R rows, C columns, p pixels per square cell. Size in OpenCV dsize order: (C*p,R*p); NumPy shape: (R*p,C*p).
- Matrix indexing is (row,col) = (r,c). A pixel point is (x,y), not (r,c). Cell bounds [c*p,(c+1)*p) × [r*p,(r+1)*p); center ((c+0.5)*p,(r+0.5)*p) in the agreed continuous cell-boundary convention. Use a consistent raster mapping when drawing.
- H_f2g maps F to G; H_g2f is its inverse. Homogeneous point: divide projected x,y by w; reject nonfinite/near-zero w. Normalize matrix only for comparison, not for averaging.
- Corner order is cyclic, non-self-intersecting, same winding. Geometric first corner is not guaranteed to be the upright text corner; recognition decides orientation.
- For np.rot90-style CCW rotation in a W×H raster, 90° maps (x,y) to 90° CCW -> (y,W-1-x); 180° -> (W-1-x,H-1-y); 270° CCW -> (H-1-y,x). These are pixel-center transforms; continuous cell-boundary transforms use W/H without -1. Choose one coordinate convention at each interface and explicitly convert; validate against actual rotated arrays. H'_f2g = R_k @ H_f2g; swap dimensions at 90/270. Never rotate only the letters.
- Overlay is rendered in G and mapped to F with H_g2f from the current valid pose. Occlusion mask shares the same canonical grid and orientation. Mirror final composite once, then draw readable HUD; raw source mirroring is a distinct concern.

## Required tests (not implemented)
Round-trip points, corners at 45°, grid center projections, all four rotations including non-square arrays, mirror alignment, invalid/degenerate homography, alpha and mask alignment. Coordinate changes require review from geometry, recognition, tracking and AR owners.
