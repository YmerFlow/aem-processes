"""Setup script for AEM process types."""

from setuptools import setup, find_packages

setup(
    name="aem-processes",
    version="0.1.1",
    description="AEM (Airborne Electromagnetic) process type implementations for YmerFlow",
    packages=find_packages(),
    install_requires=[
        "fsspec",
        "s3fs",
        "gcsfs",
        "libaarhusxyz[normalisation,3d] @ git+https://github.com/YmerFlow/libaarhusxyz.git", #"libaarhusxyz[normalisation,3d]>=0.0.41",
        "numpy",
        "pandas",
        "msgpack",
        "msgpack-numpy",
        "python-slugify",
        "pyyaml",
        "swaggerspect>=0.1.9",
        "utm",  # Required by SimPEG
        "scipy",     # Interpolation for gridding (scipy methods)
        "pyinterp==2025.11.0",  # Parallel 3-D interpolation; last release requiring Boost >= 1.79 (Trixie has 1.83)
        "pyproj",    # UTM → geographic coordinate conversion for pyinterp
        "xarray",    # Dataset construction for gridding
        "webxtile>=0.0.8",
    ],
    extras_require={
        'all': [
            "emeraldprocessing @ git+https://github.com/YmerFlow/emerald-processing-em.git",
            "simpeg @ git+https://github.com/YmerFlow/simpeg.git@ymerflow-master",
            "meerkat-monitor>=0.2",
            "ymerflow-processing @ git+https://github.com/YmerFlow/ymerflow-processing.git@parallelization",
        ]
    },
    entry_points={
        "ymerflow.process_types": [
            "import_skytem=aem_processes.import_process:LibaarhusXYZImporter",
            "import_ymerflow_aem=aem_processes.import_msgpack_process:MsgpackImporter",
            "import_geosoft_gdb=aem_processes.import_gdb_process:GeosoftGDBImporter",
            "process_tem=aem_processes.processing_process:Processing",
            "invert_tem=aem_processes.inversion_process:Inversion",
            "forward_tem=aem_processes.forward_process:Forward",
            "grid_tem=aem_processes.gridding_process:Gridding",
            "grid_split_tem=aem_processes.grid_split_process:GridSplit",
            "join_tem=aem_processes.join_process:Join",
            "compare_tem_models=aem_processes.compare_process:CompareModels",
            "apply_manual_edits=aem_processes.apply_manual_edits:ApplyManualEdits",
            "yf_process_tem=aem_processes.yf_processing_process:YFProcessTEM",
            "yf_qc_tem=aem_processes.yf_processing_process:YFQCTEM",
        ],
        "simpeg.static_instrument": [
            "Measured TEM=simpeg.electromagnetics.utils.static_instrument:MeasuredTEMXYZSystem",
            "Synthetic TEM=simpeg.electromagnetics.utils.static_instrument:SyntheticTEMXYZSystem",
        ],
    },
)
