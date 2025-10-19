#!/usr/bin/env python3
"""
Monitor the progress of LLaVA model download
"""
import time
import os
from pathlib import Path
import psutil

def format_size(bytes):
    """Convert bytes to human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes < 1024:
            return f"{bytes:.2f} {unit}"
        bytes /= 1024
    return f"{bytes:.2f} PB"

def get_download_dir_size(path):
    """Get total size of all files in directory"""
    return sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())

def monitor_download():
    """Monitor the download progress"""
    download_dir = Path("models/llava_model")
    if not download_dir.exists():
        print("❌ LLaVA model directory not found. Start the download first.")
        return
    
    print("🚀 Monitoring LLaVA download progress...")
    print("Press Ctrl+C to stop monitoring\n")
    
    # Get initial size
    last_size = get_download_dir_size(download_dir)
    last_time = time.time()
    
    try:
        while True:
            # Get current size and calculate speed
            current_size = get_download_dir_size(download_dir)
            current_time = time.time()
            
            # Calculate download speed
            size_diff = current_size - last_size
            time_diff = current_time - last_time
            speed = size_diff / time_diff if time_diff > 0 else 0
            
            # Update last values
            last_size = current_size
            last_time = current_time
            
            # Clear screen and print stats
            os.system('cls' if os.name == 'nt' else 'clear')
            print("📊 LLaVA Download Monitor")
            print("=" * 40)
            print(f"Downloaded: {format_size(current_size)}")
            print(f"Download speed: {format_size(speed)}/s")
            
            # Estimate time remaining (very rough estimate)
            remaining_gb = (13.5 - (current_size / (1024**3)))  # 13.5GB total
            if speed > 0 and remaining_gb > 0:
                sec_remaining = (remaining_gb * 1024**3) / speed
                hours = int(sec_remaining // 3600)
                minutes = int((sec_remaining % 3600) // 60)
                print(f"Estimated time remaining: {hours}h {minutes}m")
            
            print("\n🔄 Monitoring... (Press Ctrl+C to stop)")
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

if __name__ == "__main__":
    monitor_download()
