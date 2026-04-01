## Kurze Erklärung

* __configs__: 
  * *deklarativ* (YAML/JSON),   
  * versionierbar, 
  * diff-fähig
  * Keine hard-code pfade


* __data/raw__: 
  * ``data/raw/<project>/<date>/<run_id>/...``
  * `` raw_frames/ ``
    * ``/ frame_000001.png``   *# optional; oder chunked video/container*
    * ``...``
  * `` raw_stream/ ``
    * ``/ camera_packets.bin``   *# optional (wenn man device-level sichern will)*
    * ``...``
  * ``manifests/``
    * ``checksums.sha256``
    * ``file_inventory.csv``
  * ``metadata/``
    * ``run_metadata.json``
    * ``config_snapshot.yaml`` *# exakt verwendete Config (frozen)*
    * ``environment.json`` # *python, pip freeze, git hash, hostname, os*
  * keine Nachbearbeitung im Rohordner


* __derived, processes__:
  * ``data/derived/<project>/<date>/<run_id>/...``
    * ``tables/...``
      * ``frames.parquet`` *# frame-level metadata (ts, exposure, dropped)*
      * ``rods.parquet`` *# pro frame x rod: angle, translation, qc metrics*
      * ``ball.parquet`` *# ball detections*
      * ``events.parquet`` *# segmentation, actions, labels*
    * ``metadata/...`` 
      * ``schema_versions.json``


* __artifacts/__::
  * ``artifacts/<run_id>/...``
    * ``calibration /``
      * ``intrinsics_mtx.npy``
      * ``dist.npy``
      * ``homography_H.npy``
      * ``undistort_map1.npy``
      * ``undistort_map2.npy``
      * ``combined_map.npy``
    * ``qc /``
      * ``calibration_report.md``
      * ``cv_qc_summary.json``
      * ``figures / ...``
    * ``logs /``
      * ``pipeline.jsonl``
      * ``profiling.pstats``
    * ``previews /``
      * ``annotated_video.mp4`` *# optional*
      * ``sample_frames / ...``
  * alles was nicht Rohdaten sind, aber zur Reproduktion/Validierung notwendig ist:
    * Kalibrierparameter
    * Transformationsmaps
    * QC-Plots
    * Logs


* __scripts/__:
  * reproduzierbare Entry-Points (CLI), die auf ``` src/ ``` aufsetzen