import streamlit as st
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime
import io

# Page config
st.set_page_config(
    page_title="GPU Diagnostic Dashboard",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-card {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
    }
    .danger-card {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #dc3545;
    }
    .success-card {
        background-color: #d1edff;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
    }
</style>
""", unsafe_allow_html=True)

def load_sample_data():
    """Load the sample data provided"""
    sample_data = {
        "device_count": 1,
        "results": {
            "gpu_0": {
                "metadata": {
                    "timestamp": "2025-08-04T22:07:23.893975",
                    "version": "0.1.0",
                    "duration": 60,
                    "enhanced_mode": True
                },
                "gpu_info": {
                    "name": "Tesla T4",
                    "Temperature (C)": 55,
                    "Power Usage (W)": 11.152,
                    "Memory Used (MB)": 265,
                    "Memory Total (MB)": 15360,
                    "Fan Speed (%)": "Not supported"
                },
                "metrics": {
                    "timestamp": "2025-08-04T22:07:23.893886",
                    "baseline_temp": 55,
                    "baseline_power": 11.748,
                    "max_temp": 77,
                    "max_power": 72.01,
                    "avg_utilization": 97.08433734939759,
                    "temperature_stability": {
                        "stability_score": 70.53741655034968,
                        "std_dev": 5.217817894749341,
                        "max_delta": 22,
                        "avg_rate_of_change": 0.3373493975903614
                    },
                    "stress_test_results": {
                        "matrix_multiply": {
                            "iterations": 407,
                            "tflops": 3.724042736190822,
                            "avg_time_per_iter": 0.03690584754475212,
                            "matrix_size": 4096
                        },
                        "memory_bandwidth": {
                            "iterations": 1135,
                            "bandwidth_gbps": 243.5875181138275,
                            "size_mb": 1024
                        },
                        "vram_stress": {
                            "target_usage_pct": 85,
                            "actual_allocated_gb": 13.454072217,
                            "num_tensors": 51,
                            "operation_time": 0.17683696746826172,
                            "stable": True
                        },
                        "mixed_precision": {
                            "fp32": {
                                "tflops": 3.4422027580610908,
                                "iterations": 752
                            },
                            "fp16": {
                                "tflops": 18.234124055625276,
                                "iterations": 3981,
                                "hardware_supported": True
                            },
                            "int8": {
                                "tflops": 4.091979502202971,
                                "iterations": 894,
                                "hardware_supported": True
                            },
                            "fp16_speedup": 5.29,
                            "int8_speedup": 1.19
                        }
                    },
                    "telemetry_sample": [
                        {"timestamp": 1754345233.7798305, "temp_c": 74, "power_w": 68.236, "gpu_util_pct": 99, "throttling": True},
                        {"timestamp": 1754345234.283251, "temp_c": 74, "power_w": 71.574, "gpu_util_pct": 99, "throttling": True},
                        {"timestamp": 1754345235.2903032, "temp_c": 74, "power_w": 70.64, "gpu_util_pct": 99, "throttling": True},
                        {"timestamp": 1754345236.297535, "temp_c": 75, "power_w": 70.357, "gpu_util_pct": 96, "throttling": True},
                        {"timestamp": 1754345237.3053024, "temp_c": 75, "power_w": 70.748, "gpu_util_pct": 93, "throttling": True},
                        {"timestamp": 1754345238.317313, "temp_c": 75, "power_w": 70.162, "gpu_util_pct": 92, "throttling": True},
                        {"timestamp": 1754345239.3255372, "temp_c": 76, "power_w": 70.151, "gpu_util_pct": 94, "throttling": True},
                        {"timestamp": 1754345240.35515, "temp_c": 76, "power_w": 71.281, "gpu_util_pct": 99, "throttling": True},
                        {"timestamp": 1754345241.3703372, "temp_c": 76, "power_w": 71.476, "gpu_util_pct": 98, "throttling": True},
                        {"timestamp": 1754345242.377913, "temp_c": 77, "power_w": 71.085, "gpu_util_pct": 99, "throttling": True}
                    ]
                }
            }
        }
    }
    return sample_data

def create_performance_overview(gpu_data, gpu_name):
    """Create performance overview cards"""
    metrics = gpu_data['metrics']
    stress_results = metrics['stress_test_results']
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Matrix Multiply",
            f"{stress_results['matrix_multiply']['tflops']:.2f} TFLOPS",
            help="Peak compute performance for matrix operations"
        )
    
    with col2:
        st.metric(
            "Memory Bandwidth",
            f"{stress_results['memory_bandwidth']['bandwidth_gbps']:.1f} GB/s",
            help="Memory throughput performance"
        )
    
    with col3:
        st.metric(
            "Max Temperature",
            f"{metrics['max_temp']}°C",
            f"{metrics['max_temp'] - metrics['baseline_temp']}°C",
            help="Peak temperature during stress test"
        )
    
    with col4:
        st.metric(
            "Avg Utilization",
            f"{metrics['avg_utilization']:.1f}%",
            help="Average GPU utilization during test"
        )

def create_thermal_analysis(gpu_data, gpu_name):
    """Create thermal analysis charts"""
    st.subheader(f"🌡️ Thermal Analysis - {gpu_name}")
    
    telemetry = gpu_data['metrics']['telemetry_sample']
    if not telemetry:
        st.warning("No telemetry data available")
        return
    
    df = pd.DataFrame(telemetry)
    df['time_offset'] = (df['timestamp'] - df['timestamp'].min())
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Temperature over time
        fig_temp = go.Figure()
        fig_temp.add_trace(go.Scatter(
            x=df['time_offset'],
            y=df['temp_c'],
            mode='lines+markers',
            name='Temperature',
            line=dict(color='red', width=2),
            marker=dict(size=4)
        ))
        
        # Add throttling indicators
        throttling_data = df[df['throttling'] == True]
        if not throttling_data.empty:
            fig_temp.add_trace(go.Scatter(
                x=throttling_data['time_offset'],
                y=throttling_data['temp_c'],
                mode='markers',
                name='Throttling',
                marker=dict(color='orange', size=8, symbol='triangle-up')
            ))
        
        fig_temp.update_layout(
            title="Temperature Timeline",
            xaxis_title="Time (seconds)",
            yaxis_title="Temperature (°C)",
            height=400
        )
        st.plotly_chart(fig_temp, use_container_width=True)
    
    with col2:
        # Power consumption
        fig_power = go.Figure()
        fig_power.add_trace(go.Scatter(
            x=df['time_offset'],
            y=df['power_w'],
            mode='lines+markers',
            name='Power Usage',
            line=dict(color='blue', width=2),
            marker=dict(size=4)
        ))
        
        fig_power.update_layout(
            title="Power Consumption Timeline",
            xaxis_title="Time (seconds)",
            yaxis_title="Power (W)",
            height=400
        )
        st.plotly_chart(fig_power, use_container_width=True)

def create_throughput_analysis(gpu_data, gpu_name):
    """Create throughput and performance timeline analysis"""
    st.subheader(f"📊 Performance Timeline - {gpu_name}")
    
    telemetry = gpu_data['metrics']['telemetry_sample']
    if not telemetry:
        st.warning("No telemetry data available")
        return
    
    df = pd.DataFrame(telemetry)
    df['time_offset'] = (df['timestamp'] - df['timestamp'].min())
    
    # Calculate approximate throughput based on utilization and max TFLOPS
    stress_results = gpu_data['metrics']['stress_test_results']
    max_tflops = stress_results['matrix_multiply']['tflops']
    
    # Estimate current throughput based on utilization and thermal throttling
    df['estimated_tflops'] = df['gpu_util_pct'] / 100 * max_tflops
    df['power_efficiency'] = df['estimated_tflops'] / (df['power_w'] / 100)  # TFLOPS per 100W
    
    # Create subplots for multiple metrics
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('GPU Utilization Over Time', 'Estimated Throughput (TFLOPS)',
                       'Power Efficiency Timeline', 'Memory Bandwidth Utilization'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]],
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )
    
    # GPU Utilization timeline
    fig.add_trace(
        go.Scatter(
            x=df['time_offset'],
            y=df['gpu_util_pct'],
            mode='lines+markers',
            name='GPU Utilization',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=3)
        ),
        row=1, col=1
    )
    
    # Add throttling overlay on utilization
    throttling_data = df[df['throttling'] == True]
    if not throttling_data.empty:
        fig.add_trace(
            go.Scatter(
                x=throttling_data['time_offset'],
                y=throttling_data['gpu_util_pct'],
                mode='markers',
                name='Throttling Events',
                marker=dict(color='red', size=6, symbol='x')
            ),
            row=1, col=1
        )
    
    # Estimated throughput timeline
    fig.add_trace(
        go.Scatter(
            x=df['time_offset'],
            y=df['estimated_tflops'],
            mode='lines+markers',
            name='Estimated TFLOPS',
            line=dict(color='#ff7f0e', width=2),
            marker=dict(size=3)
        ),
        row=1, col=2
    )
    
    # Power efficiency timeline
    fig.add_trace(
        go.Scatter(
            x=df['time_offset'],
            y=df['power_efficiency'],
            mode='lines+markers',
            name='Power Efficiency',
            line=dict(color='#2ca02c', width=2),
            marker=dict(size=3)
        ),
        row=2, col=1
    )
    
    # Memory bandwidth utilization (if available)
    if 'mem_bandwidth_pct' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df['time_offset'],
                y=df['mem_bandwidth_pct'],
                mode='lines+markers',
                name='Memory Bandwidth %',
                line=dict(color='#d62728', width=2),
                marker=dict(size=3)
            ),
            row=2, col=2
        )
    else:
        # If no memory bandwidth data, show memory utilization
        if 'mem_util_pct' in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df['time_offset'],
                    y=df['mem_util_pct'],
                    mode='lines+markers',
                    name='Memory Utilization %',
                    line=dict(color='#9467bd', width=2),
                    marker=dict(size=3)
                ),
                row=2, col=2
            )
    
    # Update layout
    fig.update_xaxes(title_text="Time (seconds)", row=1, col=1)
    fig.update_xaxes(title_text="Time (seconds)", row=1, col=2)
    fig.update_xaxes(title_text="Time (seconds)", row=2, col=1)
    fig.update_xaxes(title_text="Time (seconds)", row=2, col=2)
    
    fig.update_yaxes(title_text="Utilization (%)", row=1, col=1)
    fig.update_yaxes(title_text="TFLOPS", row=1, col=2)
    fig.update_yaxes(title_text="TFLOPS/100W", row=2, col=1)
    fig.update_yaxes(title_text="Bandwidth/Memory (%)", row=2, col=2)
    
    fig.update_layout(
        height=600,
        showlegend=False,
        title_text=f"Performance Metrics Timeline - {gpu_name}"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Add performance insights
    col1, col2, col3 = st.columns(3)
    
    with col1:
        avg_util = df['gpu_util_pct'].mean()
        util_stability = df['gpu_util_pct'].std()
        st.metric(
            "Avg GPU Utilization",
            f"{avg_util:.1f}%",
            f"±{util_stability:.1f}%",
            help="Average utilization with standard deviation"
        )
    
    with col2:
        avg_throughput = df['estimated_tflops'].mean()
        peak_throughput = df['estimated_tflops'].max()
        throughput_efficiency = (avg_throughput / max_tflops) * 100
        st.metric(
            "Avg Throughput",
            f"{avg_throughput:.2f} TFLOPS",
            f"{throughput_efficiency:.1f}% of peak",
            help="Average sustained throughput vs theoretical peak"
        )
    
    with col3:
        avg_efficiency = df['power_efficiency'].mean()
        st.metric(
            "Power Efficiency",
            f"{avg_efficiency:.3f} TFLOPS/100W",
            help="Average computational efficiency per 100W"
        )

def create_performance_breakdown(gpu_data, gpu_name):
    """Create performance breakdown charts"""
    st.subheader(f"⚡ Performance Breakdown - {gpu_name}")
    
    stress_results = gpu_data['metrics']['stress_test_results']
    mixed_precision = stress_results['mixed_precision']
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Mixed precision performance
        precisions = []
        tflops_vals = []
        colors = []
        
        if 'fp32' in mixed_precision:
            precisions.append('FP32')
            tflops_vals.append(mixed_precision['fp32']['tflops'])
            colors.append('#1f77b4')
        
        if 'fp16' in mixed_precision and mixed_precision['fp16'].get('hardware_supported'):
            precisions.append('FP16')
            tflops_vals.append(mixed_precision['fp16']['tflops'])
            colors.append('#ff7f0e')
        
        if 'int8' in mixed_precision and mixed_precision['int8'].get('hardware_supported'):
            precisions.append('INT8')
            tflops_vals.append(mixed_precision['int8']['tflops'])
            colors.append('#2ca02c')
        
        fig_precision = go.Figure(data=[
            go.Bar(x=precisions, y=tflops_vals, marker_color=colors)
        ])
        
        fig_precision.update_layout(
            title="Mixed Precision Performance",
            xaxis_title="Precision Type",
            yaxis_title="TFLOPS",
            height=400
        )
        st.plotly_chart(fig_precision, use_container_width=True)
    
    with col2:
        # Performance efficiency (TFLOPS per Watt)
        telemetry = gpu_data['metrics']['telemetry_sample']
        if telemetry:
            avg_power = np.mean([t['power_w'] for t in telemetry])
            matrix_tflops = stress_results['matrix_multiply']['tflops']
            efficiency = matrix_tflops / avg_power if avg_power > 0 else 0
            
            fig_efficiency = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = efficiency,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Performance Efficiency<br>(TFLOPS/Watt)"},
                gauge = {
                    'axis': {'range': [None, 0.2]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 0.05], 'color': "lightgray"},
                        {'range': [0.05, 0.1], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 0.15
                    }
                }
            ))
            
            fig_efficiency.update_layout(height=400)
            st.plotly_chart(fig_efficiency, use_container_width=True)

def create_memory_analysis(gpu_data, gpu_name):
    """Create memory analysis section"""
    st.subheader(f"💾 Memory Analysis - {gpu_name}")
    
    gpu_info = gpu_data['gpu_info']
    stress_results = gpu_data['metrics']['stress_test_results']
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Memory usage breakdown
        total_mb = gpu_info['Memory Total (MB)']
        used_mb = gpu_info['Memory Used (MB)']
        vram_test_gb = stress_results['vram_stress']['actual_allocated_gb']
        vram_test_mb = vram_test_gb * 1024
        
        labels = ['Available', 'System Used', 'VRAM Test Allocation']
        values = [
            total_mb - used_mb - vram_test_mb,
            used_mb,
            vram_test_mb
        ]
        
        fig_memory = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            hole=0.3,
            marker_colors=['lightblue', 'orange', 'lightgreen']
        )])
        
        fig_memory.update_layout(
            title="Memory Allocation",
            height=400
        )
        st.plotly_chart(fig_memory, use_container_width=True)
    
    with col2:
        # Memory bandwidth utilization
        bandwidth_gbps = stress_results['memory_bandwidth']['bandwidth_gbps']
        
        # Estimated theoretical bandwidth for T4 (around 320 GB/s)
        theoretical_bandwidth = 320  # This should be part of your GPU database
        utilization_pct = (bandwidth_gbps / theoretical_bandwidth) * 100
        
        fig_bandwidth = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = utilization_pct,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Memory Bandwidth<br>Utilization (%)"},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkgreen"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 80], 'color': "yellow"},
                    {'range': [80, 100], 'color': "lightgreen"}
                ]
            }
        ))
        
        fig_bandwidth.update_layout(height=400)
        st.plotly_chart(fig_bandwidth, use_container_width=True)

def create_health_status(gpu_data, gpu_name):
    """Create health status cards"""
    st.subheader(f"🏥 Health Status - {gpu_name}")
    
    metrics = gpu_data['metrics']
    temp_stability = metrics['temperature_stability']
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Temperature stability
        stability_score = temp_stability['stability_score']
        if stability_score > 80:
            status_class = "success-card"
            status_text = "Excellent"
        elif stability_score > 60:
            status_class = "warning-card"
            status_text = "Good"
        else:
            status_class = "danger-card"
            status_text = "Poor"
        
        st.markdown(f"""
        <div class="{status_class}">
            <h4>Temperature Stability</h4>
            <p><strong>{status_text}</strong> ({stability_score:.1f}/100)</p>
            <p>Std Dev: {temp_stability['std_dev']:.1f}°C</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Throttling analysis
        telemetry = metrics.get('telemetry_sample', [])
        throttling_events = sum(1 for t in telemetry if t.get('throttling', False))
        throttling_pct = (throttling_events / len(telemetry)) * 100 if telemetry else 0
        
        if throttling_pct < 10:
            status_class = "success-card"
            status_text = "Minimal"
        elif throttling_pct < 50:
            status_class = "warning-card"
            status_text = "Moderate"
        else:
            status_class = "danger-card"
            status_text = "Significant"
        
        st.markdown(f"""
        <div class="{status_class}">
            <h4>Throttling Events</h4>
            <p><strong>{status_text}</strong> ({throttling_pct:.1f}%)</p>
            <p>{throttling_events}/{len(telemetry)} samples</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        # VRAM stability
        vram_stable = metrics['stress_test_results']['vram_stress']['stable']
        
        if vram_stable:
            status_class = "success-card"
            status_text = "Stable"
        else:
            status_class = "danger-card"
            status_text = "Unstable"
        
        st.markdown(f"""
        <div class="{status_class}">
            <h4>VRAM Stability</h4>
            <p><strong>{status_text}</strong></p>
            <p>No memory errors detected</p>
        </div>
        """, unsafe_allow_html=True)

def create_multi_gpu_comparison(data):
    """Create multi-GPU comparison charts"""
    if data['device_count'] <= 1:
        return
    
    st.header("🔄 Multi-GPU Comparison")
    
    # Extract data for all GPUs
    gpu_names = []
    tflops_values = []
    bandwidth_values = []
    max_temps = []
    avg_utils = []
    
    for gpu_key, gpu_data in data['results'].items():
        gpu_names.append(gpu_data['gpu_info']['name'])
        tflops_values.append(gpu_data['metrics']['stress_test_results']['matrix_multiply']['tflops'])
        bandwidth_values.append(gpu_data['metrics']['stress_test_results']['memory_bandwidth']['bandwidth_gbps'])
        max_temps.append(gpu_data['metrics']['max_temp'])
        avg_utils.append(gpu_data['metrics']['avg_utilization'])
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Performance comparison
        fig_comparison = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Compute Performance (TFLOPS)', 'Memory Bandwidth (GB/s)'),
            vertical_spacing=0.15
        )
        
        fig_comparison.add_trace(
            go.Bar(x=gpu_names, y=tflops_values, name='TFLOPS', marker_color='blue'),
            row=1, col=1
        )
        
        fig_comparison.add_trace(
            go.Bar(x=gpu_names, y=bandwidth_values, name='Bandwidth', marker_color='green'),
            row=2, col=1
        )
        
        fig_comparison.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig_comparison, use_container_width=True)
    
    with col2:
        # Thermal and utilization comparison
        fig_thermal = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Max Temperature (°C)', 'Average Utilization (%)'),
            vertical_spacing=0.15
        )
        
        fig_thermal.add_trace(
            go.Bar(x=gpu_names, y=max_temps, name='Temperature', marker_color='red'),
            row=1, col=1
        )
        
        fig_thermal.add_trace(
            go.Bar(x=gpu_names, y=avg_utils, name='Utilization', marker_color='orange'),
            row=2, col=1
        )
        
        fig_thermal.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig_thermal, use_container_width=True)

def main():
    st.title("🖥️ GPU Diagnostic Dashboard")
    st.markdown("Comprehensive analysis of GPU performance, thermal characteristics, and health metrics")
    
    # Sidebar for file upload and options
    with st.sidebar:
        st.header("📁 Data Input")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload GPU Report JSON",
            type=['json'],
            help="Upload your GPU diagnostic report in JSON format"
        )
        
        # Option to use sample data
        use_sample = st.checkbox("Use Sample Data", value=True)
        
        if uploaded_file is not None:
            try:
                data = json.load(uploaded_file)
                use_sample = False
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
                data = None
        elif use_sample:
            data = load_sample_data()
        else:
            data = None
        
        if data:
            st.success(f"✅ Loaded data for {data['device_count']} GPU(s)")
            
            # Display options
            st.header("🎛️ Display Options")
            show_raw_data = st.checkbox("Show Raw Data")
            auto_refresh = st.checkbox("Auto Refresh", value=False)
            
            if auto_refresh:
                st.rerun()
    
    if not data:
        st.info("👆 Please upload a GPU report JSON file or enable sample data in the sidebar")
        return
    
    # Main dashboard content
    if data['device_count'] > 1:
        create_multi_gpu_comparison(data)
        st.divider()
    
    # Individual GPU analysis
    for gpu_key, gpu_data in data['results'].items():
        gpu_name = gpu_data['gpu_info']['name']
        gpu_index = gpu_key.split('_')[1]
        
        st.header(f"🎯 GPU {gpu_index}: {gpu_name}")
        
        create_performance_overview(gpu_data, gpu_name)
        st.divider()
        
        create_thermal_analysis(gpu_data, gpu_name)
        st.divider()
        
        create_performance_breakdown(gpu_data, gpu_name)
        st.divider()
        
        create_memory_analysis(gpu_data, gpu_name)
        st.divider()
        
        create_health_status(gpu_data, gpu_name)
        
        if data['device_count'] > 1:
            st.divider()
    
    # Raw data display
    if 'show_raw_data' in locals() and show_raw_data:
        st.header("📋 Raw Data")
        with st.expander("View JSON Data"):
            st.json(data)

if __name__ == "__main__":
    main()
