#!/usr/bin/env python3
"""Create a Flux logo PNG using pure Python (no external deps)."""
import struct
import zlib
import math

def create_flux_logo_png(width=512, height=512):
    """Create a professional Flux logo with stylized F letterform and flow lines."""
    pixels = []
    cx, cy = width // 2, height // 2
    
    for y in range(height):
        row = []
        for x in range(width):
            dx = x - cx
            dy = y - cy
            dist = math.sqrt(dx*dx + dy*dy)
            
            if dist < 240:
                # Dark background with subtle gradient
                t = dist / 240.0
                r = int(10 + 10 * t)
                g = int(14 + 14 * t)
                b = int(26 + 20 * t)
                
                # Subtle grid pattern
                if (x % 50 < 1 or y % 50 < 1) and dist < 230:
                    r = min(r + 8, 255)
                    g = min(g + 8, 255)
                    b = min(b + 12, 255)
                
                # Stylized F letterform
                # Vertical stem: x=196-224, y=140-372
                in_f = False
                if 196 <= x <= 224 and 140 <= y <= 372:
                    in_f = True
                # Top horizontal bar: x=196-312, y=140-164
                if 196 <= x <= 312 and 140 <= y <= 164:
                    in_f = True
                # Middle horizontal bar: x=196-280, y=236-260
                if 196 <= x <= 280 and 236 <= y <= 260:
                    in_f = True
                
                if in_f:
                    # Cyan gradient for F
                    t2 = (y - 140) / 232.0
                    r = int(0 + 0 * t2)
                    g = int(150 + 62 * t2)
                    b = int(200 + 55 * t2)
                
                # Flow line 1: from (312, 152) curving right
                # Approximate with line segments
                def line_dist(x1, y1, x2, y2, px, py):
                    dx = x2 - x1
                    dy = y2 - y1
                    if dx == 0 and dy == 0:
                        return math.sqrt((px-x1)**2 + (py-y1)**2)
                    t = max(0, min(1, ((px-x1)*dx + (py-y1)*dy) / (dx*dx + dy*dy)))
                    proj_x = x1 + t * dx
                    proj_y = y1 + t * dy
                    return math.sqrt((px-proj_x)**2 + (py-proj_y)**2)
                
                # Flow line 1: (312,152) -> (340,152) -> (360,170) -> (380,170) -> (410,150) -> (430,150)
                d1 = line_dist(312, 152, 340, 152, x, y)
                d2 = line_dist(340, 152, 360, 170, x, y)
                d3 = line_dist(360, 170, 380, 170, x, y)
                d4 = line_dist(380, 170, 410, 150, x, y)
                d5 = line_dist(410, 150, 430, 150, x, y)
                min_d1 = min(d1, d2, d3, d4, d5)
                if min_d1 < 2:
                    r, g, b = 0, 229, 255
                
                # Flow line 2: (312, 248) -> (340, 248) -> (355, 265) -> (375, 265) -> (405, 245) -> (425, 245)
                d6 = line_dist(312, 248, 340, 248, x, y)
                d7 = line_dist(340, 248, 355, 265, x, y)
                d8 = line_dist(355, 265, 375, 265, x, y)
                d9 = line_dist(375, 265, 405, 245, x, y)
                d10 = line_dist(405, 245, 425, 245, x, y)
                min_d2 = min(d6, d7, d8, d9, d10)
                if min_d2 < 1.5:
                    r, g, b = 0, 229, 255
                
                # Precision dots
                if 337 <= x <= 343 and 149 <= y <= 155:
                    r, g, b = 0, 229, 255
                if 372 <= x <= 378 and 245 <= y <= 251:
                    r, g, b = 0, 229, 255
                
                row.extend([r, g, b, 255])
            else:
                row.extend([0, 0, 0, 0])
        
        pixels.append(row)
    
    # Build PNG
    def make_chunk(chunk_type, data):
        chunk = chunk_type + data
        crc = struct.pack('>I', zlib.crc32(chunk) & 0xffffffff)
        return struct.pack('>I', len(data)) + chunk + crc
    
    signature = b'\x89PNG\r\n\x1a\n'
    ihdr_data = struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)
    ihdr = make_chunk(b'IHDR', ihdr_data)
    
    raw_data = b''
    for row in pixels:
        raw_data += b'\x00'
        raw_data += bytes(row)
    
    compressed = zlib.compress(raw_data, 9)
    idat = make_chunk(b'IDAT', compressed)
    iend = make_chunk(b'IEND', b'')
    
    return signature + ihdr + idat + iend

def main():
    png_data = create_flux_logo_png()
    output_path = '/data/data/com.termux/files/home/NekoAITarderV1/assets/branding/flux-logo.png'
    with open(output_path, 'wb') as f:
        f.write(png_data)
    print(f"Logo created: {output_path}")
    print(f"Size: {len(png_data)} bytes")

if __name__ == "__main__":
    main()
