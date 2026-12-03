"""
# TASK 4: ASSIGN HOTEL NEIGHBORHOODS
# CS4371 Group Project 2 - SafeStay
#
# This script:
# 1. Loads hotel coordinates and Seattle neighborhood polygons.
# 2. Uses ray-casting to determine whether a hotel is inside a polygon.
# 3. Assigns each hotel its neighborhood.
# 4. Saves the neighborhood assignments.
"""

import json

HOTEL_FILE = "cache/task4/seattle_hotels.json"
BOUNDARY_FILE = "data/seattle_neighborhoods.geojson"
OUTPUT_FILE = "cache/task4/hotels_with_neighborhoods.json"


def point_in_polygon(point, polygon):
    x, y = point
    inside = False

    for ring in polygon:
        ring_inside = False
        j = len(ring) - 1

        for i in range(len(ring)):
            xi, yi = ring[i]
            xj, yj = ring[j]

            if ((yi > y) != (yj > y)):
                intersection_x = (xj - xi) * (y - yi) / (yj - yi) + xi

                if x < intersection_x:
                    ring_inside = not ring_inside

            j = i

        if ring_inside:
            inside = not inside

    return inside


def geometry_contains_point(point, geometry):
    geometry_type = geometry["type"]
    coordinates = geometry["coordinates"]

    if geometry_type == "Polygon":
        return point_in_polygon(point, coordinates)

    if geometry_type == "MultiPolygon":
        return any(point_in_polygon(point, polygon) for polygon in coordinates)

    return False


def find_neighborhood(longitude, latitude, features):
    point = (longitude, latitude)

    for feature in features:
        geometry = feature["geometry"]
        neighborhood = feature["properties"]["L_HOOD"]

        if geometry_contains_point(point, geometry):
            return neighborhood

    return "Unknown"


def main():
    with open(HOTEL_FILE, "r") as f:
        hotel_data = json.load(f)

    with open(BOUNDARY_FILE, "r") as f:
        boundary_data = json.load(f)

    features = boundary_data["features"]
    hotels = hotel_data["hotels"]

    for hotel in hotels:
        geo = hotel.get("geo") or {}

        latitude = geo.get("latitude")
        longitude = geo.get("longitude")

        if latitude is not None and longitude is not None:
            hotel["neighborhood"] = find_neighborhood(
                longitude, latitude, features
            )
        else:
            hotel["neighborhood"] = "Unknown"

    with open(OUTPUT_FILE, "w") as f:
        json.dump(hotels, f, indent=2)

    assigned = sum(
        hotel["neighborhood"] != "Unknown"
        for hotel in hotels
    )

    print(f"Hotels processed: {len(hotels)}")
    print(f"Neighborhoods assigned: {assigned}")
    print(f"Unknown neighborhoods: {len(hotels) - assigned}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nSample assignments:")
    for hotel in hotels[:10]:
        print(f"{hotel['name']} -> {hotel['neighborhood']}")


if __name__ == "__main__":
    main()
