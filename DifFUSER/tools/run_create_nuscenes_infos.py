import sys, types, os
os.chdir('/data_minio/data0/diffusionDrive/DifFUSER/tools')
sys.path.insert(0, '/data_minio/data0/diffusionDrive/DifFUSER/tools')

class FakeNuScenesDataset:
    NameMapping = {
        "movable_object.barrier": "barrier",
        "vehicle.bicycle": "bicycle",
        "vehicle.bus.bendy": "bus",
        "vehicle.bus.rigid": "bus",
        "vehicle.car": "car",
        "vehicle.construction": "construction_vehicle",
        "vehicle.motorcycle": "motorcycle",
        "human.pedestrian.adult": "pedestrian",
        "human.pedestrian.child": "pedestrian",
        "human.pedestrian.construction_worker": "pedestrian",
        "human.pedestrian.police_officer": "pedestrian",
        "movable_object.trafficcone": "traffic_cone",
        "vehicle.trailer": "trailer",
        "vehicle.truck": "truck",
    }

for name in [
    'mmdet3d', 'mmdet3d.core', 'mmdet3d.core.bbox', 'mmdet3d.core.bbox.box_np_ops', 'mmdet3d.datasets'
]:
    sys.modules[name] = types.ModuleType(name)
sys.modules['mmdet3d.core.bbox.box_np_ops'].points_cam2img = lambda *a, **k: None
sys.modules['mmdet3d.datasets'].NuScenesDataset = FakeNuScenesDataset

from data_converter import nuscenes_converter

root = '/data_minio/data0/diffusionDrive/DifFUSER/data/nuscenes'
print('Starting create_nuscenes_infos v1.0-trainval ...', flush=True)
nuscenes_converter.create_nuscenes_infos(root, 'nuscenes', version='v1.0-trainval', max_sweeps=10)
print('Done trainval', flush=True)
