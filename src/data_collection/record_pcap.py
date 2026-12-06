import time
from contextlib import closing
# from ouster.sdk.examples import client, pcap
from datetime import datetime
from ouster.sdk import client, pcap
from ouster.sdk._bindings.client import LidarMode,UDPProfileLidar, TimestampMode
from more_itertools import time_limited

def record_pcap(hostname, n_seconds):
    with closing(client.SensorPacketSource([(hostname, config)],buf_size=640).single_source(0)) as source:
        time_part = datetime.now().strftime("%Y%m%d_%H%M%S%f")
        meta = source.metadata
        fname_base = f"{meta.prod_line}_{meta.sn}_{meta.config.lidar_mode}_{time_part}"
        print(f"Writing to: {fname_base}.pcap (Ctrl-C to stop early)")
        source_it = time_limited(n_seconds, source)
        n_packets = pcap.record(source_it, f"{fname_base}.pcap")
        print(f"Captured {n_packets} packets")

def record_json(hostname):
    with closing(client.SensorPacketSource([(hostname, config)], buf_size=640).single_source(0)) as source:
        time_part = datetime.now().strftime("%Y%m%d_%H%M%S%f")
        meta = source.metadata
        fname_base = f"{meta.prod_line}_{meta.sn}_{meta.config.lidar_mode}_{time_part}"
        print(f"Saving sensor metadata to: {fname_base}.json")
        with open(f"{fname_base}.json", "w") as f:
            f.write(source.metadata.to_json_string())

if __name__ == "__main__":
    # hostname = "os-122211001778.local"
    hostname = "os-122211001621.local"
    n_seconds = 1800
    config = client.SensorConfig()
    # config.udp_port_lidar =  7502
    # config.udp_port_imu = 7503
    # config.azimuth_window=(0,360000)
    # config.signal_multiplier = 1
    # config.timestamp_mode = TimestampMode.TIME_FROM_PTP_1588
    config.udp_profile_lidar = UDPProfileLidar.PROFILE_LIDAR_RNG15_RFL8_NIR8
    config.lidar_mode=LidarMode.MODE_1024x20
    while True:
        record_json(hostname)
        record_pcap(hostname, n_seconds)
        time.sleep(0.001)
