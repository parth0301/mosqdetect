from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
from PIL.ExifTags import TAGS, GPSTAGS
import os
import csv
import folium
from datetime import datetime
import numpy as np
import cv2


def get_exif_data(image_path):
    try:
        image = Image.open(image_path)
        
        if hasattr(image, 'getexif'):
            exif_data = image.getexif()
            if exif_data:
                exif_dict = {}
                for tag_id in exif_data:
                    exif_dict[tag_id] = exif_data.get(tag_id)
                return exif_dict
        
        if hasattr(image, '_getexif'):
            exif_data = image._getexif()
            if exif_data:
                return exif_data
        
        if hasattr(image, 'info'):
            if 'exif' in image.info:
                from PIL import ExifTags
                exif_dict = {}
                try:
                    exif = image.info['exif']
                    if exif:
                        from PIL.ExifTags import TAGS
                        exif_dict = {}
                        return None
                except:
                    pass
        
        return None
    except Exception as e:
        print(f"Error reading EXIF from {image_path}: {e}")
        return None


def get_geotagging(exif_data, debug=False):
    if not exif_data:
        if debug:
            print("  [DEBUG] No EXIF data found")
        return None
    
    gps_info = {}
    gps_data = None
    
    GPS_INFO_TAG = 34853
    if GPS_INFO_TAG in exif_data:
        gps_data = exif_data[GPS_INFO_TAG]
        if debug:
            print(f"  [DEBUG] Found GPSInfo tag: {type(gps_data)}")
    
    if not gps_data:
        for tag, value in exif_data.items():
            decoded = TAGS.get(tag, tag)
            if decoded == "GPSInfo":
                gps_data = value
                if debug:
                    print(f"  [DEBUG] Found GPSInfo by name: {type(gps_data)}")
                break
    
    if gps_data:
        if isinstance(gps_data, dict):
            for gps_tag in gps_data:
                sub_decoded = GPSTAGS.get(gps_tag, gps_tag)
                gps_info[sub_decoded] = gps_data[gps_tag]
                if debug:
                    print(f"  [DEBUG] GPS Tag {gps_tag} ({sub_decoded}): {gps_data[gps_tag]}")
        elif isinstance(gps_data, tuple):
            if debug:
                print(f"  [DEBUG] GPS data is tuple with {len(gps_data)} elements")
            for i, item in enumerate(gps_data):
                if isinstance(item, tuple) and len(item) == 2:
                    tag_id, value = item
                    sub_decoded = GPSTAGS.get(tag_id, tag_id)
                    gps_info[sub_decoded] = value
                    if debug:
                        print(f"  [DEBUG] GPS Tuple[{i}] {tag_id} ({sub_decoded}): {value}")
    
    return gps_info if gps_info else None


def convert_to_degrees(value):
    """Convert GPS coordinates to degrees - handles multiple formats"""
    try:
        if isinstance(value, tuple) and len(value) == 3:
            d, m, s = value
            if isinstance(d, tuple):
                d = d[0] / d[1] if d[1] != 0 else 0
            if isinstance(m, tuple):
                m = m[0] / m[1] if m[1] != 0 else 0
            if isinstance(s, tuple):
                s = s[0] / s[1] if s[1] != 0 else 0
            return float(d) + (float(m) / 60.0) + (float(s) / 3600.0)
        
        elif isinstance(value, list) and len(value) >= 3:
            d, m, s = value[0], value[1], value[2]
            if isinstance(d, (tuple, list)):
                d = d[0] / d[1] if len(d) > 1 and d[1] != 0 else d[0]
            if isinstance(m, (tuple, list)):
                m = m[0] / m[1] if len(m) > 1 and m[1] != 0 else m[0]
            if isinstance(s, (tuple, list)):
                s = s[0] / s[1] if len(s) > 1 and s[1] != 0 else s[0]
            return float(d) + (float(m) / 60.0) + (float(s) / 3600.0)
        
        elif isinstance(value, (int, float)):
            return float(value)
        
        return None
    except Exception as e:
        print(f"  [ERROR] Converting degrees: {e}, value: {value}")
        return None


def add_gps_overlay(image_path, lat, lon):
    try:
        img = cv2.imread(image_path)
        if img is None:
            pil_img = Image.open(image_path)
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        if img is None:
            return
        
        text1 = f"Lat: {lat:.6f}°"
        text2 = f"Lon: {lon:.6f}°"
        
        height, width = img.shape[:2]
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        color = (0, 255, 0) 
        bg_color = (0, 0, 0)
        
        (text_width1, text_height1), _ = cv2.getTextSize(text1, font, font_scale, thickness)
        (text_width2, text_height2), _ = cv2.getTextSize(text2, font, font_scale, thickness)
        
        padding = 10
        y1 = height - padding - text_height2 - text_height1 - 10
        y2 = height - padding - text_height2
        x = padding
        
        cv2.rectangle(img, (x - 5, y1 - text_height1 - 5), 
                     (x + max(text_width1, text_width2) + 5, y2 + 5), bg_color, -1)
        
        cv2.putText(img, text1, (x, y1), font, font_scale, color, thickness)
        cv2.putText(img, text2, (x, y2), font, font_scale, color, thickness)
        
        cv2.imwrite(image_path, img)
    except Exception as e:
        print(f"  [WARNING] Could not add GPS overlay: {e}")


def get_coordinates_from_geo_format(gps_info):
    try:
        if not isinstance(gps_info, dict):
            return None, None
        
        def dms_to_decimal(dms_tuple, ref):
            if isinstance(dms_tuple, (list, tuple)) and len(dms_tuple) >= 3:
                def get_value(val):
                    if isinstance(val, (list, tuple)) and len(val) >= 2:
                        return val[0] / val[1] if val[1] != 0 else 0
                    return float(val) if val is not None else 0
                
                d = get_value(dms_tuple[0])
                m = get_value(dms_tuple[1])
                s = get_value(dms_tuple[2])
                
                dec = d + m / 60 + s / 3600
                if ref in ['S', 'W']:
                    dec = -dec
                return dec
            return None

        if 2 in gps_info and 4 in gps_info:
            gps_latitude = gps_info[2]
            gps_latitude_ref = gps_info.get(1, 'N')
            gps_longitude = gps_info[4]
            gps_longitude_ref = gps_info.get(3, 'E')
            
            lat = dms_to_decimal(gps_latitude, gps_latitude_ref)
            lon = dms_to_decimal(gps_longitude, gps_longitude_ref)
            
            if lat is not None and lon is not None:
                return lat, lon
        
        if 'GPSLatitude' in gps_info and 'GPSLongitude' in gps_info:
            gps_latitude = gps_info['GPSLatitude']
            gps_latitude_ref = gps_info.get('GPSLatitudeRef', 'N')
            gps_longitude = gps_info['GPSLongitude']
            gps_longitude_ref = gps_info.get('GPSLongitudeRef', 'E')
            
            lat = dms_to_decimal(gps_latitude, gps_latitude_ref)
            lon = dms_to_decimal(gps_longitude, gps_longitude_ref)
            
            if lat is not None and lon is not None:
                return lat, lon
        
    except Exception as e:
        print(f"  [DEBUG] get_coordinates_from_geo_format error: {e}")
    return None, None


def get_coordinates(gps_info, debug=False):
    if not gps_info:
        if debug:
            print("  [DEBUG] No GPS info provided")
        return None, None
    
    try:
        if 'GPSLatitude' in gps_info and 'GPSLongitude' in gps_info:
            lat = convert_to_degrees(gps_info['GPSLatitude'])
            lon = convert_to_degrees(gps_info['GPSLongitude'])
            
            if lat is None or lon is None:
                if debug:
                    print(f"  [DEBUG] Failed to convert coordinates")
                return None, None
            
            lat_ref = gps_info.get('GPSLatitudeRef', 'N')
            lon_ref = gps_info.get('GPSLongitudeRef', 'E')
            
            if lat_ref == 'S':
                lat = -lat
            if lon_ref == 'W':
                lon = -lon
            
            return lat, lon
        
        elif 2 in gps_info and 4 in gps_info:
            if debug:
                print("  [DEBUG] Using numeric tag format")
            lat_val = gps_info[2]
            lon_val = gps_info[4]
            lat_ref = gps_info.get(1, 'N')
            lon_ref = gps_info.get(3, 'E')
            
            lat = convert_to_degrees(lat_val)
            lon = convert_to_degrees(lon_val)
            
            if lat is None or lon is None:
                return None, None
            
            if lat_ref == 'S':
                lat = -lat
            if lon_ref == 'W':
                lon = -lon
            
            return lat, lon
        
        else:
            if debug:
                print(f"  [DEBUG] Available GPS keys: {list(gps_info.keys())}")
            for key, value in gps_info.items():
                if 'lat' in str(key).lower() and 'ref' not in str(key).lower():
                    if debug:
                        print(f"  [DEBUG] Found potential lat key: {key}")
                if 'lon' in str(key).lower() and 'ref' not in str(key).lower():
                    if debug:
                        print(f"  [DEBUG] Found potential lon key: {key}")
        
        return None, None
    except Exception as e:
        if debug:
            print(f"  [ERROR] Getting coordinates: {e}")
        return None, None


def detect_and_geolocate(model_path, source_dir, save_dir="resultant_images", 
                         csv_output="breeding_locations.csv", map_output="breeding_map.html"):
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    if not os.path.exists(source_dir):
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    print(f"Model loaded successfully. Classes: {list(model.names.values())}")
    
    os.makedirs(save_dir, exist_ok=True)
    print(f"Output directory: {os.path.abspath(save_dir)}")
    
    breeding_locations = []
    
    image_files = [f for f in os.listdir(source_dir) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'))]
    
    if not image_files:
        print(f"Warning: No images found in {source_dir}")
        return
    
    print(f"Processing {len(image_files)} images from: {source_dir}")
    
    for img_file in image_files:
        img_path = os.path.join(source_dir, img_file)
        
        exif_data = get_exif_data(img_path)
        gps_info = get_geotagging(exif_data)
        lat, lon = get_coordinates(gps_info, debug=True)
        
        if not lat or not lon:
            try:
                img = Image.open(img_path)
                exif_raw = img._getexif() if hasattr(img, '_getexif') else None
                if exif_raw:
                    GPS_INFO_TAG = 34853
                    if GPS_INFO_TAG in exif_raw:
                        gps_raw = exif_raw[GPS_INFO_TAG]
                        lat, lon = get_coordinates_from_geo_format(gps_raw)
                        if lat and lon:
                            print(f"  [INFO] GPS found using GPSMapCamera format!")
                    
                    if not lat or not lon:
                        exif_dict = {}
                        for tag, value in exif_raw.items():
                            decoded = TAGS.get(tag, tag)
                            if decoded == "GPSInfo":
                                gps_data = {}
                                for t in value:
                                    sub_decoded = GPSTAGS.get(t, t)
                                    gps_data[sub_decoded] = value[t]
                                exif_dict[decoded] = gps_data
                        
                        if 'GPSInfo' in exif_dict:
                            gps_alt = exif_dict['GPSInfo']
                            lat, lon = get_coordinates_from_geo_format(gps_alt)
                            if lat and lon:
                                print(f"  [INFO] GPS found using alternative decoded format!")
            except Exception as e:
                if True:
                    print(f"  [DEBUG] Alternative method error: {e}")
        
        results = model.predict(
            source=img_path,
            imgsz=256,
            conf=0.3,
            save=False
        )
        
        for r in results:
            detections = r.boxes
            
            for i, det in enumerate(detections):
                class_id = int(det.cls[0])
                class_name = model.names[class_id]
                confidence = float(det.conf[0])
                
                if class_name == 'Breeding Place' and lat and lon:
                    breeding_locations.append({
                        'image': img_file,
                        'latitude': lat,
                        'longitude': lon,
                        'confidence': confidence,
                        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    })
            
            save_path = os.path.join(save_dir, img_file)
            r.save(filename=save_path)
            
            if lat and lon:
                add_gps_overlay(save_path, lat, lon)
        
        print(f"\n{'='*60}")
        print(f"Image: {img_file}")
        if lat and lon:
            print(f"✓ GPS Coordinates Found:")
            print(f"  Latitude:  {lat:.6f}°")
            print(f"  Longitude: {lon:.6f}°")
            print(f"  Google Maps: https://www.google.com/maps?q={lat},{lon}")
        else:
            print(f"✗ No GPS data found")
            print(f"  [DEBUG] EXIF data exists: {exif_data is not None}")
            if exif_data:
                gps_debug = get_geotagging(exif_data, debug=True)
                if gps_debug:
                    print(f"  [DEBUG] GPS info keys: {list(gps_debug.keys())}")
                else:
                    print(f"  [DEBUG] Could not extract GPS info from EXIF")
        print(f"{'='*60}")
    
    if breeding_locations:
        with open(csv_output, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['image', 'latitude', 'longitude', 'confidence', 'timestamp']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(breeding_locations)
        
        print(f"\n✓ Saved {len(breeding_locations)} breeding locations to {csv_output}")
        
        create_map(breeding_locations, map_output)
        print(f"✓ Created interactive map at {map_output}")
    else:
        print("\nNo breeding places with GPS data detected.")
    
    print(f"\nDetection complete. Check '{save_dir}' for annotated images.")


def create_map(locations, output_file="breeding_map.html"):
    
    if not locations:
        print("No locations to map.")
        return
    
    avg_lat = sum(loc['latitude'] for loc in locations) / len(locations)
    avg_lon = sum(loc['longitude'] for loc in locations) / len(locations)
    
    m = folium.Map(location=[avg_lat, avg_lon], zoom_start=13)
    
    for loc in locations:
        popup_text = f"""
        <b>Breeding Place Detected</b><br>
        Image: {loc['image']}<br>
        Probability: {loc['confidence']:.2%}<br>
        Time: {loc['timestamp']}<br>
        Coordinates: ({loc['latitude']:.6f}, {loc['longitude']:.6f})
        """
        
        folium.Marker(
            location=[loc['latitude'], loc['longitude']],
            popup=folium.Popup(popup_text, max_width=300),
            icon=folium.Icon(color='red', icon='exclamation-triangle', prefix='fa'),
            tooltip=f"Breeding Place - {loc['confidence']:.1%}"
        ).add_to(m)
    
    if len(locations) > 1:
        from folium.plugins import HeatMap
        heat_data = [[loc['latitude'], loc['longitude']] for loc in locations]
        HeatMap(heat_data, radius=15, blur=25, gradient={
            0.0: 'blue',
            0.5: 'yellow', 
            1.0: 'red'
        }).add_to(m)
    
    m.save(output_file)


if __name__ == "__main__":
    BASE_DIR = "E:/Parth/Mosquito-and-Vector-Detection-AI-Model"
    
    SOURCE_DIR = "E:/Parth/Mosquito-and-Vector-Detection-AI-Model/geo_dataset/images"
    
    MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/train7/weights/best.pt")
    
    SAVE_DIR = os.path.join(BASE_DIR, "resultant_images")
    CSV_OUTPUT = os.path.join(BASE_DIR, "breeding_locations.csv")
    MAP_OUTPUT = os.path.join(BASE_DIR, "breeding_map.html")
    
    print("=" * 60)
    print("Mosquito & Vector Detection with Geolocation")
    print("=" * 60)
    print(f"Model: {MODEL_PATH}")
    print(f"Input Images: {SOURCE_DIR}")
    print(f"Output Directory: {SAVE_DIR}")
    print(f"CSV Output: {CSV_OUTPUT}")
    print(f"Map Output: {MAP_OUTPUT}")
    print("=" * 60)
    print()
    
    try:
        detect_and_geolocate(
            model_path=MODEL_PATH,
            source_dir=SOURCE_DIR,
            save_dir=SAVE_DIR,
            csv_output=CSV_OUTPUT,
            map_output=MAP_OUTPUT
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()