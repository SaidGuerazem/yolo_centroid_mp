# yolo_centroid_mp

To run ============================


ros2 run yolo_centroid_mp yolo_v11_centroid_mp --ros-args \
  -p image_topic:=/flir_camera/image_raw \
  -p output_topic:=/flir_camera/centroids \
  -p conf_thres:=0.6 \
  -p device:=cuda \
  -p save_images:=true \
  -p save_dir:=detections/FLIR
  
