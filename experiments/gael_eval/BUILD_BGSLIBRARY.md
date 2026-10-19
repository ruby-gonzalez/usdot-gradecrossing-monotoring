# Building the real SuBSENSE (bgslibrary) for E13

`run_gael.py` needs the compiled `pybgs` module from bgslibrary. The `pybgs` in `gaels_branch/.venv` on the original
laptop was a stand-in built on MOG2, so the real library was built from source. Everything goes under
`data/gael_eval/_build/`, which is not in git. macOS, Apple Silicon, AppleClang 21, CMake >= 3.10.

1. **OpenCV 4.10.0 from source**, with only the modules bgslibrary needs:

   ```bash
   B=data/gael_eval/_build
   git clone --depth 1 --branch 4.10.0 https://github.com/opencv/opencv.git $B/opencv
   cmake -S $B/opencv -B $B/opencv-build -DCMAKE_BUILD_TYPE=Release \
         -DBUILD_LIST=core,imgproc,imgcodecs,highgui,video,features2d,flann,calib3d \
         -DWITH_ADE=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_opencv_python3=OFF \
         -DCMAKE_INSTALL_PREFIX=$PWD/$B/opencv-install
   cmake --build $B/opencv-build -j 8 && cmake --install $B/opencv-build
   ```

   - `WITH_ADE=OFF` avoids a failed download of the ADE graph library.
   - `features2d` must be in `BUILD_LIST`: bgslibrary needs it.

2. **bgslibrary** (commit 5acc575, version 3.3.0), Python module only, built against that OpenCV and the Python that
   will run the harness:

   ```bash
   git clone https://github.com/andrewssobral/bgslibrary.git $B/bgslibrary
   cmake -S $B/bgslibrary -B $B/bgs-build -DCMAKE_BUILD_TYPE=Release \
         -DBGS_PYTHON_SUPPORT=ON -DBGS_PYTHON_ONLY=ON \
         -DOpenCV_DIR=$PWD/$B/opencv-install/lib/cmake/opencv4 \
         -DPYTHON_EXECUTABLE=<path to the Python used for run_gael.py>
   cmake --build $B/bgs-build -j 8
   ```

   The result is `$B/bgs-build/pybgs.cpython-312-darwin.so`. `run_gael.py` puts that folder first on `sys.path` and
   checks that the real module was loaded.

3. **Speed:** real SuBSENSE runs at about 1.5 frames per second per process at 1280×720. Run several recordings in
   parallel. The raw masks are saved (FFV1), so `run_gael.py --replay` re-runs the blob, tracker and dwell stages
   without recomputing SuBSENSE.

   Setting `OPENCV_FOR_THREADS_NUM=1` made it slower, so leave threading at the default.
