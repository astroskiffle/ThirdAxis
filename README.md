# Normal Map Rebuilder

## Install and run (Windows, Python 3.9+)
    
    [[py normalmap.py ]]                     (GUI)
    py normalmap.py rock.dds             (writes rock_normal.png)
    py normalmap.py *.tga --bits 16      (batch)
    py normalmap.py a.png -o b.png --layout dxt5nm --flip-green

Other flags: `--swap-xy`, `--renormalise`, `--overwrite`. In the GUI: Open, check the layout and preview, then Save.

## The maths
With each channel scaled to 0..1:

    X = 2*R - 1        (R is read from alpha for DXT5nm)
    Y = 2*G - 1
    Z = sqrt(max(0, 1 - X^2 - Y^2))
    B = (Z + 1) / 2

Check by hand: R=G=128 gives B=255. R=204, G=128 gives X=0.6, Z=0.8, B=230 (229.5 before rounding).

## Assumptions, and how to change them
- Tangent-space map, linear data, channels storing -1..1 as 0..1. Signed BC5 is detected from the DDS header.
- Green is kept as it is. Use "Flip green" / `--flip-green` to convert DirectX <-> OpenGL. It never changes Z, and it is not auto-detected.
- Layout is auto-detected; override with the dropdown or `--layout`.
- ATI2 is read as X first. If red and green come out exchanged, use "Swap X and Y".
- Default output is 8-bit. Pick 16-bit in the GUI or with `--bits 16`.
- Invalid pixels (X^2+Y^2 > 1) get Z=0, keeping red and green. Renormalise changes them instead. The reported percentage ignores tiny rounding overshoots.
- PNG output is RGB with no alpha, gamma or colour-profile data. In your engine, import it as a normal map (not sRGB).

## Testing
    py test_normalmap.py
This builds hemisphere samples in `samples/` (RG PNG and TGA, DXT5nm PNG, BC5 DDS), rebuilds them and compares with the true values. Open them in the GUI too: the result should be a smooth bluish dome.

## Limitations
- DDS: top mip only. BC5 and BC3/DXT5 use the built-in decoder; other formats rely on Pillow.
- Object-space maps cannot be rebuilt this way, because Z may be negative.
- 16-bit output cannot recover detail that an 8-bit or compressed source has lost. Errors in blue are largest on steep slopes.
- Detection is a heuristic for PNG/TGA. Check the preview.
