import time
import traceback
import logging
from contextlib import closing
from datetime import datetime
from ouster.sdk import client, pcap
from ouster.sdk._bindings.client import LidarMode, UDPProfileLidar, TimestampMode
from more_itertools import time_limited



def record_pcap(hostname, n_seconds, config):
    try:
        with closing(client.SensorPacketSource([(hostname, config)], buf_size=640).single_source(0)) as source:
            time_part = datetime.now().strftime("%Y%m%d_%H%M%S%f")
            meta = source.metadata
            fname_base = f"{meta.prod_line}_{meta.sn}_{meta.config.lidar_mode}_{time_part}"
            print(f"Writing to: {fname_base}.pcap (Ctrl-C to stop early)")
            source_it = time_limited(n_seconds, source)
            n_packets = pcap.record(source_it, f"{fname_base}.pcap")
            print(f"Captured {n_packets} packets")
            return True
    except Exception as e:
        error_msg = f"Error in record_pcap: {str(e)}"
        print(error_msg)
        logging.error(error_msg)
        logging.error(traceback.format_exc())
        return False


def record_json(hostname, config):
    try:
        with closing(client.SensorPacketSource([(hostname, config)], buf_size=640).single_source(0)) as source:
            time_part = datetime.now().strftime("%Y%m%d_%H%M%S%f")
            meta = source.metadata
            fname_base = f"{meta.prod_line}_{meta.sn}_{meta.config.lidar_mode}_{time_part}"
            print(f"Saving sensor metadata to: {fname_base}.json")
            with open(f"{fname_base}.json", "w") as f:
                f.write(source.metadata.to_json_string())
            return True
    except Exception as e:
        error_msg = f"Error in record_json: {str(e)}"
        print(error_msg)
        logging.error(error_msg)
        logging.error(traceback.format_exc())
        return False


def main_loop(hostname, n_seconds, config):
    consecutive_errors = 0
    max_consecutive_errors = 5

    while True:
        try:
            # 记录每次循环开始
            print("Starting new recording cycle")
            logging.info("Starting new recording cycle")

            # 尝试记录JSON
            json_success = record_json(hostname, config)

            # 尝试记录PCAP
            pcap_success = record_pcap(hostname, n_seconds, config)

            # 如果两者都成功，重置错误计数
            if json_success and pcap_success:
                consecutive_errors = 0
                print("Recording cycle completed successfully")
                logging.info("Recording cycle completed successfully")
            else:
                consecutive_errors += 1
                print(f"Recording cycle had errors. Consecutive errors: {consecutive_errors}")
                logging.warning(f"Recording cycle had errors. Consecutive errors: {consecutive_errors}")

            # 如果连续错误太多，可能需要额外处理（如重新连接或重启）
            if consecutive_errors >= max_consecutive_errors:
                print(f"Too many consecutive errors ({consecutive_errors}). Resetting connection...")
                logging.error(f"Too many consecutive errors ({consecutive_errors}). Resetting connection...")
                time.sleep(5)  # 等待一段时间后再尝试
                consecutive_errors = 0

            # 短暂休息后继续下一个循环
            time.sleep(0.001)

        except KeyboardInterrupt:
            # 允许用户通过Ctrl+C优雅地退出程序
            logging.info("Program terminated by user (KeyboardInterrupt)")
            print("\nProgram terminated by user. Exiting...")
            break

        except Exception as e:
            # 捕获所有其他异常，记录并继续
            error_msg = f"Unexpected error in main loop: {str(e)}"
            print(error_msg)
            logging.error(error_msg)
            logging.error(traceback.format_exc())
            consecutive_errors += 1
            time.sleep(1)  # 出错后稍微延长等待时间
            continue


if __name__ == "__main__":
    # 配置信息
    # hostname = "os-122211001778.local"
    hostname = "os-122211001621.local"
    n_seconds = 1800  # 30分钟

    config = client.SensorConfig()
    config.udp_profile_lidar = UDPProfileLidar.PROFILE_LIDAR_RNG15_RFL8_NIR8
    config.lidar_mode = LidarMode.MODE_1024x20

    # 记录程序启动
    logging.info("Program started")

    try:
        # 执行主循环
        main_loop(hostname, n_seconds, config)
    except Exception as e:
        # 捕获主循环中未处理的异常
        fatal_error_msg = f"Fatal error: {str(e)}"
        print(fatal_error_msg)
        logging.critical(fatal_error_msg)
        logging.critical(traceback.format_exc())
    finally:
        # 确保在任何情况下都会记录程序结束
        print("Program ended")
        logging.info("Program ended")