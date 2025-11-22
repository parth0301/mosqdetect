import os
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

def dms_to_decimal(degrees, minutes, seconds, ref):
    dec = degrees + minutes / 60 + seconds / 3600
    if ref in ['S', 'W']:
        dec = -dec
    return dec

def get_lat_long(exif):
    gps_info = exif.get('GPSInfo')
    if gps_info is None:
        return None
    try:
        gps_latitude = gps_info[2]
        gps_latitude_ref = gps_info[1]
        gps_longitude = gps_info[4]
        gps_longitude_ref = gps_info[3]
        lat = dms_to_decimal(gps_latitude[0][0]/gps_latitude[0][1],
                             gps_latitude[1][0]/gps_latitude[1][1],
                             gps_latitude[2][0]/gps_latitude[2][1],
                             gps_latitude_ref)
        lon = dms_to_decimal(gps_longitude[0][0]/gps_longitude[0][1],
                             gps_longitude[1][0]/gps_longitude[1][1],
                             gps_longitude[2][0]/gps_longitude[2][1],
                             gps_longitude_ref)
        return lat, lon
    except Exception:
        return None

def get_exif(fn):
    img = Image.open(fn)
    exif_data = img._getexif()
    if not exif_data:
        return {}
    exif = {}
    for tag, value in exif_data.items():
        decoded = TAGS.get(tag, tag)
        if decoded == "GPSInfo":
            gps_data = {}
            for t in value:
                sub_decoded = GPSTAGS.get(t, t)
                gps_data[sub_decoded] = value[t]
            exif[decoded] = gps_data
        else:
            exif[decoded] = value
    return exif

geo_image_folder = 'geo_dataset/images'
locations = []
for img_name in sorted(os.listdir(geo_image_folder)):
    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(geo_image_folder, img_name)
        exif = get_exif(img_path)
        coords = get_lat_long(exif)
        if coords:
            locations.append(coords)

if locations:
    print(f"Breeding zone path:")
    for i, (lat, lon) in enumerate(locations, start=1):
        print(f"Point {i}: ({lat:.6f}, {lon:.6f})")
    print(f"\nBreeding zone: from ({locations[0][0]:.6f}, {locations[0][1]:.6f}) to ({locations[-1][0]:.6f}, {locations[-1][1]:.6f})")
else:
    print("No GPS coordinates found in images.")