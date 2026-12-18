
from pathlib import Path
from urllib.request import urlretrieve

MODELS_DIR = Path(__file__).parent / "models"

MODELS = {
    "deploy.prototxt": (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "samples/dnn/face_detector/deploy.prototxt"
    ),
    "res10_300x300_ssd_iter_140000.caffemodel": (
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
        "dnn_samples_face_detector_20170830/"
        "res10_300x300_ssd_iter_140000.caffemodel"
    ),
    "age_deploy.prototxt": (
        "https://raw.githubusercontent.com/spmallick/learnopencv/"
        "master/AgeGender/age_deploy.prototxt"
    ),
    "age_net.caffemodel": (
        "https://github.com/GilLevi/AgeGenderDeepLearning/"
        "raw/master/models/age_net.caffemodel"
    ),
}


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for filename, url in MODELS.items():
        destination = MODELS_DIR / filename

        if destination.exists() and destination.stat().st_size > 0:
            print(f"[SKIP] {filename}")
            continue

        print(f"[DOWNLOAD] {filename}")

        try:
            urlretrieve(url, destination)

            if destination.stat().st_size == 0:
                raise RuntimeError("Downloaded file is empty")

            print(f"[SUCCESS] {filename}")

        except Exception:
            destination.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    main()
