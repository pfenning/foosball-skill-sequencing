# Undistort + Homography + Koordinaten-Mapping

"""
build_undistort_maps(...), build_homography_map(...), build_combined_map(...)

functions importiert weder io_hardware noch scripts
"""

#compute_optimal_camera_matrix(mtx, dist, image_size, alpha=0.0) -> (camera_mtx, roi)
#build_undistort_maps(mtx, dist, camera_mtx, image_size) -> (map1, map2)
#build_homography_inverse(H) -> H_inv
#build_combined_map(map1, map2, H, image_size, interpolation: str) -> map_combined
# Wichtig: map_combined ist ein Runtime-Objekt, nicht Config.