from setuptools import setup
import os
from glob import glob

package_name = "yolo_centroid_mp"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        # Required so ROS 2 can discover the package
        ("share/ament_index/resource_index/packages", [os.path.join("resource", package_name)]),
        ("share/" + package_name, ["package.xml"]),

        # Install model weights into the package share directory
        (os.path.join("share", package_name, "models"), glob("models/*.pt")),

        # (Optional but recommended) Install launch files if you add them later
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Arikakite",
    maintainer_email="griz@griz.com",
    description="YOLOv11 centroid detector (ROS 2) using multiprocessing",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "yolo_v11_centroid_mp = yolo_centroid_mp.yolo_v11_centroid_mp_node:main",
        ],
    },
)

