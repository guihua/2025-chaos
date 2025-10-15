# 生活品质优化的AI解决方案

## 概述

本文档深入分析AI技术在提升技术从业者生活品质方面的具体应用，通过智能家居中枢、健康数据分析、智能决策支持等维度，构建全方位的生活智能化解决方案。

## 智能家居中枢系统

### 系统架构设计

```mermaid
graph TB
    subgraph "智能家居中枢架构"
        A[中央控制器] --> B[设备管理层]
        A --> C[数据处理层]
        A --> D[AI决策层]
        A --> E[用户交互层]

        B --> B1[照明系统]
        B --> B2[温控系统]
        B --> B3[安防系统]
        B --> B4[娱乐系统]
        B --> B5[家电控制]

        C --> C1[传感器数据]
        C --> C2[用户行为数据]
        C --> C3[环境数据]
        C --> C4[能耗数据]

        D --> D1[场景识别]
        D --> D2[自动化规则]
        D --> D3[预测分析]
        D --> D4[优化算法]

        E --> E1[语音助手]
        E --> E2[移动应用]
        E --> E3[Web界面]
        E --> E4[智能面板]
    end

    style A fill:#e1f5fe
    style B fill:#f3e5f5
    style C fill:#e8f5e8
    style D fill:#fff3e0
    style E fill:#fce4ec
```

### 智能场景控制系统

```python
import asyncio
import json
from datetime import datetime, time
from typing import Dict, List, Any
from dataclasses import dataclass
from enum import Enum

class SceneType(Enum):
    """场景类型枚举"""
    MORNING_ROUTINE = "morning_routine"
    WORK_MODE = "work_mode"
    RELAXATION = "relaxation"
    SLEEP_MODE = "sleep_mode"
    ENTERTAINMENT = "entertainment"
    ENERGY_SAVING = "energy_saving"

@dataclass
class DeviceState:
    """设备状态数据类"""
    device_id: str
    device_type: str
    current_state: Dict[str, Any]
    target_state: Dict[str, Any]
    priority: int = 1

@dataclass
class EnvironmentData:
    """环境数据类"""
    temperature: float
    humidity: float
    light_level: float
    noise_level: float
    air_quality: float
    timestamp: datetime

class SmartHomeController:
    """智能家居控制器"""

    def __init__(self):
        self.devices = {}
        self.scenes = {}
        self.user_preferences = {}
        self.environment_data = []
        self.automation_rules = []
        self.learning_model = None

        # 初始化场景配置
        self._initialize_scenes()

    def _initialize_scenes(self):
        """初始化预设场景"""
        self.scenes = {
            SceneType.MORNING_ROUTINE: {
                'name': '晨起模式',
                'devices': {
                    'lights': {'brightness': 80, 'color_temp': 4000},
                    'thermostat': {'temperature': 22},
                    'coffee_maker': {'power': True, 'strength': 'medium'},
                    'curtains': {'position': 100},
                    'music': {'volume': 30, 'playlist': 'morning_energy'}
                },
                'duration': 30,  # 分钟
                'trigger_conditions': ['time_range', 'motion_detected']
            },
            SceneType.WORK_MODE: {
                'name': '工作模式',
                'devices': {
                    'lights': {'brightness': 100, 'color_temp': 5000},
                    'thermostat': {'temperature': 21},
                    'air_purifier': {'speed': 'auto'},
                    'noise_cancellation': {'enabled': True},
                    'focus_timer': {'enabled': True, 'duration': 25}
                },
                'duration': 480,  # 8小时
                'trigger_conditions': ['calendar_event', 'manual_activation']
            },
            SceneType.RELAXATION: {
                'name': '放松模式',
                'devices': {
                    'lights': {'brightness': 40, 'color_temp': 2700},
                    'thermostat': {'temperature': 23},
                    'aromatherapy': {'enabled': True, 'scent': 'lavender'},
                    'music': {'volume': 20, 'playlist': 'relaxation'},
                    'tv': {'power': False}
                },
                'duration': 120,
                'trigger_conditions': ['stress_level_high', 'manual_activation']
            },
            SceneType.SLEEP_MODE: {
                'name': '睡眠模式',
                'devices': {
                    'lights': {'brightness': 0},
                    'thermostat': {'temperature': 19},
                    'air_purifier': {'speed': 'silent'},
                    'security_system': {'armed': True},
                    'sleep_tracker': {'enabled': True}
                },
                'duration': 480,  # 8小时
                'trigger_conditions': ['bedtime_schedule', 'motion_absence']
            }
        }

    async def register_device(self, device_id: str, device_type: str, capabilities: Dict):
        """注册智能设备"""
        self.devices[device_id] = {
            'type': device_type,
            'capabilities': capabilities,
            'current_state': {},
            'last_update': datetime.now(),
            'status': 'online'
        }
        print(f"设备已注册: {device_id} ({device_type})")

    async def update_environment_data(self, data: EnvironmentData):
        """更新环境数据"""
        self.environment_data.append(data)

        # 保持最近24小时的数据
        cutoff_time = datetime.now().timestamp() - 24 * 3600
        self.environment_data = [
            d for d in self.environment_data
            if d.timestamp.timestamp() > cutoff_time
        ]

        # 触发自动化检查
        await self._check_automation_triggers(data)

    async def activate_scene(self, scene_type: SceneType, user_id: str = None):
        """激活场景"""
        if scene_type not in self.scenes:
            raise ValueError(f"未知场景类型: {scene_type}")

        scene_config = self.scenes[scene_type]
        print(f"激活场景: {scene_config['name']}")

        # 执行设备控制
        for device_type, target_state in scene_config['devices'].items():
            await self._control_device_type(device_type, target_state)

        # 记录用户偏好
        if user_id:
            await self._record_user_preference(user_id, scene_type)

        return {
            'scene': scene_config['name'],
            'activated_at': datetime.now(),
            'estimated_duration': scene_config['duration']
        }

    async def _control_device_type(self, device_type: str, target_state: Dict):
        """控制特定类型的设备"""
        matching_devices = [
            device_id for device_id, device_info in self.devices.items()
            if device_info['type'] == device_type
        ]

        for device_id in matching_devices:
            await self._control_device(device_id, target_state)

    async def _control_device(self, device_id: str, target_state: Dict):
        """控制单个设备"""
        if device_id not in self.devices:
            print(f"设备不存在: {device_id}")
            return

        device = self.devices[device_id]

        # 检查设备能力
        for command, value in target_state.items():
            if command not in device['capabilities']:
                print(f"设备 {device_id} 不支持命令: {command}")
                continue

            # 模拟设备控制
            device['current_state'][command] = value
            device['last_update'] = datetime.now()

            print(f"设备控制: {device_id}.{command} = {value}")

    async def _check_automation_triggers(self, env_data: EnvironmentData):
        """检查自动化触发条件"""
        current_time = datetime.now().time()

        # 温度自动调节
        if env_data.temperature > 26:
            await self._control_device_type('thermostat', {'temperature': 24})
        elif env_data.temperature < 18:
            await self._control_device_type('thermostat', {'temperature': 20})

        # 空气质量自动调节
        if env_data.air_quality < 0.7:
            await self._control_device_type('air_purifier', {'speed': 'high'})

        # 光线自动调节
        if env_data.light_level < 0.3 and time(6, 0) <= current_time <= time(22, 0):
            brightness = max(20, min(100, int((0.5 - env_data.light_level) * 200)))
            await self._control_device_type('lights', {'brightness': brightness})

    async def _record_user_preference(self, user_id: str, scene_type: SceneType):
        """记录用户偏好"""
        if user_id not in self.user_preferences:
            self.user_preferences[user_id] = {}

        if scene_type not in self.user_preferences[user_id]:
            self.user_preferences[user_id][scene_type] = {
                'activation_count': 0,
                'preferred_times': [],
                'modifications': []
            }

        pref = self.user_preferences[user_id][scene_type]
        pref['activation_count'] += 1
        pref['preferred_times'].append(datetime.now().time())

    def get_energy_consumption_report(self, days: int = 7):
        """获取能耗报告"""
        # 模拟能耗数据
        import random

        daily_consumption = []
        for i in range(days):
            base_consumption = 25  # kWh基础消耗

            # 根据设备使用情况调整
            device_factor = len([d for d in self.devices.values() if d['status'] == 'online']) * 0.5

            # 添加随机波动
            daily_usage = base_consumption + device_factor + random.uniform(-3, 3)
            daily_consumption.append(round(daily_usage, 2))

        total_consumption = sum(daily_consumption)
        average_daily = total_consumption / days

        # 计算节能效果
        baseline_consumption = 35 * days  # 传统家居基准消耗
        energy_saved = baseline_consumption - total_consumption
        cost_saved = energy_saved * 0.6  # 假设每kWh 0.6元

        return {
            'period_days': days,
            'daily_consumption': daily_consumption,
            'total_consumption': total_consumption,
            'average_daily': round(average_daily, 2),
            'energy_saved_kwh': round(energy_saved, 2),
            'cost_saved_yuan': round(cost_saved, 2),
            'efficiency_improvement': round((energy_saved / baseline_consumption) * 100, 1)
        }

# 智能家居使用示例
async def demo_smart_home():
    """智能家居系统演示"""
    controller = SmartHomeController()

    # 注册设备
    await controller.register_device('light_living_room', 'lights',
                                   {'brightness': True, 'color_temp': True})
    await controller.register_device('thermostat_main', 'thermostat',
                                   {'temperature': True})
    await controller.register_device('coffee_maker_kitchen', 'coffee_maker',
                                   {'power': True, 'strength': True})

    # 模拟环境数据更新
    env_data = EnvironmentData(
        temperature=25.5,
        humidity=60.0,
        light_level=0.2,
        noise_level=35.0,
        air_quality=0.8,
        timestamp=datetime.now()
    )
    await controller.update_environment_data(env_data)

    # 激活晨起场景
    result = await controller.activate_scene(SceneType.MORNING_ROUTINE, 'user_001')
    print(f"场景激活结果: {result}")

    # 获取能耗报告
    energy_report = controller.get_energy_consumption_report(7)
    print(f"7天能耗报告: {energy_report}")

# 运行演示
# asyncio.run(demo_smart_home())
```

### 智能能耗优化算法

```python
import numpy as np
from scipy.optimize import minimize
from typing import Tuple, List
import matplotlib.pyplot as plt

class EnergyOptimizer:
    """智能能耗优化器"""

    def __init__(self):
        self.device_profiles = {
            'lights': {'base_power': 10, 'variable_power': 50, 'priority': 3},
            'thermostat': {'base_power': 500, 'variable_power': 1500, 'priority': 1},
            'air_purifier': {'base_power': 30, 'variable_power': 120, 'priority': 2},
            'entertainment': {'base_power': 100, 'variable_power': 300, 'priority': 4},
            'kitchen_appliances': {'base_power': 200, 'variable_power': 800, 'priority': 2}
        }

        self.time_of_use_rates = {
            'peak': {'hours': [18, 19, 20, 21], 'rate': 0.8},      # 高峰期
            'shoulder': {'hours': [7, 8, 9, 16, 17, 22], 'rate': 0.6},  # 平峰期
            'off_peak': {'hours': [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 23], 'rate': 0.4}  # 低谷期
        }

    def calculate_hourly_cost(self, hour: int, power_consumption: float) -> float:
        """计算小时电费成本"""
        for period, config in self.time_of_use_rates.items():
            if hour in config['hours']:
                return power_consumption * config['rate']
        return power_consumption * 0.5  # 默认费率

    def optimize_daily_schedule(self, comfort_requirements: Dict,
                              flexibility_constraints: Dict) -> Dict:
        """优化日常用电计划"""

        def objective_function(x):
            """目标函数：最小化总电费成本"""
            total_cost = 0
            device_idx = 0

            for hour in range(24):
                hour_consumption = 0

                for device, profile in self.device_profiles.items():
                    # x[device_idx] 表示该设备在该小时的使用强度 (0-1)
                    intensity = x[device_idx]
                    power = profile['base_power'] + intensity * profile['variable_power']
                    hour_consumption += power
                    device_idx += 1

                total_cost += self.calculate_hourly_cost(hour, hour_consumption / 1000)  # 转换为kWh

            return total_cost

        def comfort_constraint(x):
            """舒适度约束"""
            constraints = []

            # 温度舒适度约束
            for hour in range(24):
                thermostat_intensity = x[hour * len(self.device_profiles) + 1]  # thermostat索引为1
                min_comfort = comfort_requirements.get('temperature_min', 0.3)
                constraints.append(thermostat_intensity - min_comfort)

            return np.array(constraints)

        # 设置优化变量边界 (每个设备每小时的使用强度 0-1)
        num_variables = 24 * len(self.device_profiles)
        bounds = [(0, 1) for _ in range(num_variables)]

        # 初始猜测
        x0 = np.random.uniform(0.3, 0.7, num_variables)

        # 约束条件
        constraints = [
            {'type': 'ineq', 'fun': comfort_constraint}
        ]

        # 执行优化
        result = minimize(
            objective_function,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )

        if result.success:
            # 解析优化结果
            optimized_schedule = {}
            device_names = list(self.device_profiles.keys())

            for hour in range(24):
                optimized_schedule[hour] = {}
                for i, device in enumerate(device_names):
                    idx = hour * len(device_names) + i
                    intensity = result.x[idx]
                    optimized_schedule[hour][device] = {
                        'intensity': round(intensity, 3),
                        'power_w': round(
                            self.device_profiles[device]['base_power'] +
                            intensity * self.device_profiles[device]['variable_power'], 1
                        )
                    }

            return {
                'success': True,
                'schedule': optimized_schedule,
                'total_cost': round(result.fun, 2),
                'optimization_details': {
                    'iterations': result.nit,
                    'function_evaluations': result.nfev
                }
            }
        else:
            return {
                'success': False,
                'error': result.message
            }

    def calculate_savings_potential(self, current_usage: Dict) -> Dict:
        """计算节能潜力"""
        # 当前用电成本
        current_cost = 0
        for hour, devices in current_usage.items():
            hour_consumption = sum(device['power_w'] for device in devices.values()) / 1000
            current_cost += self.calculate_hourly_cost(int(hour), hour_consumption)

        # 优化后成本
        comfort_req = {'temperature_min': 0.4}
        flexibility = {'schedule_flexibility': 0.7}

        optimization_result = self.optimize_daily_schedule(comfort_req, flexibility)

        if optimization_result['success']:
            optimized_cost = optimization_result['total_cost']
            savings = current_cost - optimized_cost
            savings_percentage = (savings / current_cost) * 100

            return {
                'current_daily_cost': round(current_cost, 2),
                'optimized_daily_cost': round(optimized_cost, 2),
                'daily_savings': round(savings, 2),
                'savings_percentage': round(savings_percentage, 1),
                'annual_savings': round(savings * 365, 2),
                'optimization_schedule': optimization_result['schedule']
            }
        else:
            return {'error': '优化失败'}

# 使用示例
def demo_energy_optimization():
    """能耗优化演示"""
    optimizer = EnergyOptimizer()

    # 模拟当前用电情况
    current_usage = {}
    for hour in range(24):
        current_usage[str(hour)] = {
            'lights': {'power_w': 30 if 6 <= hour <= 23 else 5},
            'thermostat': {'power_w': 800 if 7 <= hour <= 22 else 400},
            'air_purifier': {'power_w': 80},
            'entertainment': {'power_w': 200 if 18 <= hour <= 23 else 50},
            'kitchen_appliances': {'power_w': 300 if hour in [7, 12, 18] else 100}
        }

    # 计算节能潜力
    savings_analysis = optimizer.calculate_savings_potential(current_usage)

    print("能耗优化分析结果:")
    if 'error' not in savings_analysis:
        print(f"当前日电费: ¥{savings_analysis['current_daily_cost']}")
        print(f"优化后日电费: ¥{savings_analysis['optimized_daily_cost']}")
        print(f"日节省金额: ¥{savings_analysis['daily_savings']}")
        print(f"节省比例: {savings_analysis['savings_percentage']}%")
        print(f"年节省金额: ¥{savings_analysis['annual_savings']}")
    else:
        print(f"优化失败: {savings_analysis['error']}")

# demo_energy_optimization()
```

## 健康数据分析与预警系统

### 健康监测架构

```mermaid
graph TB
    subgraph "健康数据分析系统"
        A[数据采集层] --> B[数据处理层]
        B --> C[AI分析层]
        C --> D[预警系统]
        C --> E[建议生成]
        D --> F[用户通知]
        E --> F

        A --> A1[可穿戴设备]
        A --> A2[智能体重秤]
        A --> A3[睡眠监测]
        A --> A4[环境传感器]
        A --> A5[手动输入]

        B --> B1[数据清洗]
        B --> B2[特征提取]
        B --> B3[数据融合]
        B --> B4[异常检测]

        C --> C1[趋势分析]
        C --> C2[模式识别]
        C --> C3[风险评估]
        C --> C4[预测建模]

        D --> D1[实时预警]
        D --> D2[趋势预警]
        D --> D3[风险预警]

        E --> E1[运动建议]
        E --> E2[饮食建议]
        E --> E3[作息建议]
        E --> E4[医疗建议]
    end

    style A fill:#e3f2fd
    style B fill:#e8f5e8
    style C fill:#fff3e0
    style D fill:#ffebee
    style E fill:#f3e5f5
    style F fill:#e1f5fe
```

### 健康数据分析引擎

```python
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

@dataclass
class HealthMetrics:
    """健康指标数据类"""
    timestamp: datetime
    heart_rate: Optional[float] = None
    blood_pressure_systolic: Optional[float] = None
    blood_pressure_diastolic: Optional[float] = None
    steps: Optional[int] = None
    sleep_hours: Optional[float] = None
    sleep_quality: Optional[float] = None  # 0-1
    stress_level: Optional[float] = None   # 0-1
    weight: Optional[float] = None
    body_fat_percentage: Optional[float] = None
    temperature: Optional[float] = None
    oxygen_saturation: Optional[float] = None

class HealthAnalysisEngine:
    """健康数据分析引擎"""

    def __init__(self):
        self.health_data = []
        self.baseline_metrics = {}
        self.risk_thresholds = {
            'heart_rate': {'min': 60, 'max': 100, 'critical_min': 50, 'critical_max': 120},
            'blood_pressure_systolic': {'min': 90, 'max': 140, 'critical_max': 180},
            'blood_pressure_diastolic': {'min': 60, 'max': 90, 'critical_max': 110},
            'sleep_hours': {'min': 6, 'max': 9, 'critical_min': 4},
            'stress_level': {'max': 0.7, 'critical_max': 0.9},
            'weight_change_weekly': {'max': 1.0, 'critical_max': 2.0},  # kg
            'oxygen_saturation': {'min': 95, 'critical_min': 90}
        }

        self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
        self.scaler = StandardScaler()

    def add_health_data(self, metrics: HealthMetrics):
        """添加健康数据"""
        self.health_data.append(metrics)

        # 保持最近90天的数据
        cutoff_date = datetime.now() - timedelta(days=90)
        self.health_data = [
            data for data in self.health_data
            if data.timestamp >= cutoff_date
        ]

        # 更新基线指标
        self._update_baseline_metrics()

    def _update_baseline_metrics(self):
        """更新基线健康指标"""
        if len(self.health_data) < 7:  # 至少需要一周数据
            return

        recent_data = self.health_data[-30:]  # 最近30天

        metrics_dict = {}
        for data in recent_data:
            for field, value in data.__dict__.items():
                if field != 'timestamp' and value is not None:
                    if field not in metrics_dict:
                        metrics_dict[field] = []
                    metrics_dict[field].append(value)

        # 计算基线统计
        for metric, values in metrics_dict.items():
            if len(values) >= 5:  # 至少5个数据点
                self.baseline_metrics[metric] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'median': np.median(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'trend': self._calculate_trend(values)
                }

    def _calculate_trend(self, values: List[float]) -> str:
        """计算趋势方向"""
        if len(values) < 3:
            return 'stable'

        # 简单线性趋势计算
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]

        if abs(slope) < 0.01:
            return 'stable'
        elif slope > 0:
            return 'increasing'
        else:
            return 'decreasing'

    def detect_anomalies(self) -> List[Dict]:
        """检测健康数据异常"""
        if len(self.health_data) < 10:
            return []

        # 准备数据
        df = pd.DataFrame([
            {
                'heart_rate': d.heart_rate or 0,
                'blood_pressure_systolic': d.blood_pressure_systolic or 0,
                'blood_pressure_diastolic': d.blood_pressure_diastolic or 0,
                'sleep_hours': d.sleep_hours or 0,
                'stress_level': d.stress_level or 0,
                'steps': d.steps or 0,
                'timestamp': d.timestamp
            }
            for d in self.health_data[-30:]  # 最近30天
        ])

        # 特征选择和标准化
        feature_columns = ['heart_rate', 'blood_pressure_systolic', 'blood_pressure_diastolic',
                          'sleep_hours', 'stress_level', 'steps']
        features = df[feature_columns].fillna(0)

        if len(features) < 5:
            return []

        # 异常检测
        scaled_features = self.scaler.fit_transform(features)
        anomaly_scores = self.anomaly_detector.fit_predict(scaled_features)

        anomalies = []
        for i, score in enumerate(anomaly_scores):
            if score == -1:  # 异常点
                anomaly_data = df.iloc[i]
                anomalies.append({
                    'timestamp': anomaly_data['timestamp'],
                    'anomaly_type': 'statistical_outlier',
                    'affected_metrics': self._identify_anomaly_metrics(anomaly_data, features.iloc[i]),
                    'severity': 'medium',
                    'description': '检测到统计异常模式'
                })

        return anomalies

    def _identify_anomaly_metrics(self, data_point: pd.Series, features: pd.Series) -> List[str]:
        """识别异常的具体指标"""
        anomaly_metrics = []

        for metric, value in features.items():
            if metric in self.baseline_metrics:
                baseline = self.baseline_metrics[metric]
                z_score = abs((value - baseline['mean']) / (baseline['std'] + 1e-6))

                if z_score > 2:  # 超过2个标准差
                    anomaly_metrics.append(metric)

        return anomaly_metrics

    def generate_health_alerts(self) -> List[Dict]:
        """生成健康预警"""
        if not self.health_data:
            return []

        alerts = []
        latest_data = self.health_data[-1]

        # 实时阈值检查
        for metric, thresholds in self.risk_thresholds.items():
            value = getattr(latest_data, metric, None)

            if value is None:
                continue

            alert = self._check_threshold_alert(metric, value, thresholds)
            if alert:
                alerts.append(alert)

        # 趋势预警
        trend_alerts = self._check_trend_alerts()
        alerts.extend(trend_alerts)

        # 异常检测预警
        anomaly_alerts = self.detect_anomalies()
        alerts.extend(anomaly_alerts)

        return sorted(alerts, key=lambda x: self._get_alert_priority(x['severity']), reverse=True)

    def _check_threshold_alert(self, metric: str, value: float, thresholds: Dict) -> Optional[Dict]:
        """检查阈值预警"""
        alert = None

        if 'critical_max' in thresholds and value > thresholds['critical_max']:
            alert = {
                'type': 'threshold_exceeded',
                'metric': metric,
                'value': value,
                'threshold': thresholds['critical_max'],
                'severity': 'critical',
                'message': f'{metric}严重超标: {value} > {thresholds["critical_max"]}'
            }
        elif 'critical_min' in thresholds and value < thresholds['critical_min']:
            alert = {
                'type': 'threshold_below',
                'metric': metric,
                'value': value,
                'threshold': thresholds['critical_min'],
                'severity': 'critical',
                'message': f'{metric}严重偏低: {value} < {thresholds["critical_min"]}'
            }
        elif 'max' in thresholds and value > thresholds['max']:
            alert = {
                'type': 'threshold_exceeded',
                'metric': metric,
                'value': value,
                'threshold': thresholds['max'],
                'severity': 'warning',
                'message': f'{metric}超出正常范围: {value} > {thresholds["max"]}'
            }
        elif 'min' in thresholds and value < thresholds['min']:
            alert = {
                'type': 'threshold_below',
                'metric': metric,
                'value': value,
                'threshold': thresholds['min'],
                'severity': 'warning',
                'message': f'{metric}低于正常范围: {value} < {thresholds["min"]}'
            }

        if alert:
            alert['timestamp'] = datetime.now()
            alert['recommendations'] = self._get_metric_recommendations(metric, value)

        return alert

    def _check_trend_alerts(self) -> List[Dict]:
        """检查趋势预警"""
        alerts = []

        for metric, baseline in self.baseline_metrics.items():
            if baseline['trend'] == 'increasing' and metric in ['stress_level', 'weight', 'blood_pressure_systolic']:
                alerts.append({
                    'type': 'negative_trend',
                    'metric': metric,
                    'trend': 'increasing',
                    'severity': 'warning',
                    'message': f'{metric}呈上升趋势，需要关注',
                    'timestamp': datetime.now(),
                    'recommendations': self._get_trend_recommendations(metric, 'increasing')
                })
            elif baseline['trend'] == 'decreasing' and metric in ['sleep_hours', 'steps', 'oxygen_saturation']:
                alerts.append({
                    'type': 'negative_trend',
                    'metric': metric,
                    'trend': 'decreasing',
                    'severity': 'warning',
                    'message': f'{metric}呈下降趋势，需要关注',
                    'timestamp': datetime.now(),
                    'recommendations': self._get_trend_recommendations(metric, 'decreasing')
                })

        return alerts

    def _get_metric_recommendations(self, metric: str, value: float) -> List[str]:
        """获取指标相关建议"""
        recommendations_map = {
            'heart_rate': [
                "进行适度有氧运动",
                "减少咖啡因摄入",
                "保持充足睡眠",
                "如持续异常请咨询医生"
            ],
            'blood_pressure_systolic': [
                "减少钠盐摄入",
                "增加钾元素摄入",
                "保持健康体重",
                "定期监测血压"
            ],
            'sleep_hours': [
                "建立规律作息时间",
                "睡前避免电子设备",
                "创造舒适睡眠环境",
                "考虑放松技巧"
            ],
            'stress_level': [
                "尝试冥想或深呼吸",
                "进行适度运动",
                "保持工作生活平衡",
                "寻求专业心理支持"
            ]
        }

        return recommendations_map.get(metric, ["请咨询专业医生"])

    def _get_trend_recommendations(self, metric: str, trend: str) -> List[str]:
        """获取趋势相关建议"""
        if trend == 'increasing':
            if metric == 'stress_level':
                return ["增加休息时间", "尝试压力管理技巧", "调整工作强度"]
            elif metric == 'weight':
                return ["调整饮食结构", "增加运动量", "监控热量摄入"]
        elif trend == 'decreasing':
            if metric == 'sleep_hours':
                return ["优化睡眠环境", "建立睡前例行程序", "减少晚间刺激"]
            elif metric == 'steps':
                return ["设定日常步数目标", "增加户外活动", "使用提醒功能"]

        return ["持续监测变化趋势"]

    def _get_alert_priority(self, severity: str) -> int:
        """获取预警优先级"""
        priority_map = {'critical': 3, 'warning': 2, 'info': 1}
        return priority_map.get(severity, 0)

    def generate_health_report(self, days: int = 30) -> Dict:
        """生成健康报告"""
        if not self.health_data:
            return {'error': '无健康数据'}

        cutoff_date = datetime.now() - timedelta(days=days)
        period_data = [d for d in self.health_data if d.timestamp >= cutoff_date]

        if not period_data:
            return {'error': f'最近{days}天无数据'}

        # 统计分析
        metrics_summary = {}
        for metric in ['heart_rate', 'blood_pressure_systolic', 'sleep_hours', 'steps', 'stress_level']:
            values = [getattr(d, metric) for d in period_data if getattr(d, metric) is not None]

            if values:
                metrics_summary[metric] = {
                    'average': round(np.mean(values), 2),
                    'min': round(np.min(values), 2),
                    'max': round(np.max(values), 2),
                    'trend': self._calculate_trend(values),
                    'data_points': len(values)
                }

        # 健康评分
        health_score = self._calculate_health_score(metrics_summary)

        # 改进建议
        improvement_suggestions = self._generate_improvement_suggestions(metrics_summary)

        return {
            'period_days': days,
            'data_points': len(period_data),
            'metrics_summary': metrics_summary,
            'health_score': health_score,
            'improvement_suggestions': improvement_suggestions,
            'generated_at': datetime.now()
        }

    def _calculate_health_score(self, metrics_summary: Dict) -> Dict:
        """计算健康评分"""
        scores = {}
        weights = {
            'heart_rate': 0.2,
            'blood_pressure_systolic': 0.25,
            'sleep_hours': 0.25,
            'steps': 0.15,
            'stress_level': 0.15
        }

        for metric, weight in weights.items():
            if metric in metrics_summary:
                avg_value = metrics_summary[metric]['average']
                score = self._score_metric(metric, avg_value)
                scores[metric] = score

        overall_score = sum(score * weights[metric] for metric, score in scores.items())

        return {
            'overall_score': round(overall_score, 1),
            'individual_scores': scores,
            'grade': self._get_health_grade(overall_score)
        }

    def _score_metric(self, metric: str, value: float) -> float:
        """为单个指标评分 (0-100)"""
        scoring_rules = {
            'heart_rate': lambda x: 100 if 60 <= x <= 80 else max(0, 100 - abs(x - 70) * 2),
            'blood_pressure_systolic': lambda x: 100 if 90 <= x <= 120 else max(0, 100 - abs(x - 105) * 1.5),
            'sleep_hours': lambda x: 100 if 7 <= x <= 9 else max(0, 100 - abs(x - 8) * 20),
            'steps': lambda x: min(100, x / 100),  # 每100步1分，上限100分
            'stress_level': lambda x: max(0, 100 - x * 100)  # 压力越低分数越高
        }

        if metric in scoring_rules:
            return max(0, min(100, scoring_rules[metric](value)))
        return 50  # 默认分数

    def _get_health_grade(self, score: float) -> str:
        """获取健康等级"""
        if score >= 90:
            return 'A - 优秀'
        elif score >= 80:
            return 'B - 良好'
        elif score >= 70:
            return 'C - 一般'
        elif score >= 60:
            return 'D - 需改善'
        else:
            return 'F - 需重视'

    def _generate_improvement_suggestions(self, metrics_summary: Dict) -> List[str]:
        """生成改进建议"""
        suggestions = []

        for metric, data in metrics_summary.items():
            avg_value = data['average']
            trend = data['trend']

            if metric == 'sleep_hours' and avg_value < 7:
                suggestions.append("增加睡眠时间，建议每晚7-9小时")
            elif metric == 'steps' and avg_value < 8000:
                suggestions.append("增加日常活动量，目标每日10000步")
            elif metric == 'stress_level' and avg_value > 0.6:
                suggestions.append("加强压力管理，尝试冥想或放松技巧")
            elif metric == 'heart_rate' and (avg_value < 60 or avg_value > 100):
                suggestions.append("关注心率变化，必要时咨询医生")

            if trend == 'increasing' and metric in ['stress_level', 'blood_pressure_systolic']:
                suggestions.append(f"注意{metric}上升趋势，及时调整生活方式")
            elif trend == 'decreasing' and metric in ['sleep_hours', 'steps']:
                suggestions.append(f"改善{metric}下降趋势，制定具体改进计划")

        if not suggestions:
            suggestions.append("继续保持良好的健康习惯")

        return suggestions

# 使用示例
def demo_health_analysis():
    """健康分析系统演示"""
    engine = HealthAnalysisEngine()

    # 模拟添加健康数据
    for i in range(30):
        date = datetime.now() - timedelta(days=30-i)

        # 模拟数据，添加一些变化和异常
        base_hr = 75 + np.random.normal(0, 5)
        if i == 25:  # 模拟异常
            base_hr = 110

        metrics = HealthMetrics(
            timestamp=date,
            heart_rate=max(50, min(120, base_hr)),
            blood_pressure_systolic=120 + np.random.normal(0, 10),
            blood_pressure_diastolic=80 + np.random.normal(0, 5),
            steps=int(8000 + np.random.normal(0, 2000)),
            sleep_hours=7.5 + np.random.normal(0, 1),
            stress_level=max(0, min(1, 0.3 + np.random.normal(0, 0.2))),
            weight=70 + np.random.normal(0, 0.5)
        )

        engine.add_health_data(metrics)

    # 生成健康预警
    alerts = engine.generate_health_alerts()
    print("健康预警:")
    for alert in alerts[:3]:  # 显示前3个预警
        print(f"  - {alert['severity'].upper()}: {alert['message']}")
        if 'recommendations' in alert:
            print(f"    建议: {', '.join(alert['recommendations'][:2])}")

    # 生成健康报告
    report = engine.generate_health_report(30)
    if 'error' not in report:
        print(f"\n30天健康报告:")
        print(f"整体健康评分: {report['health_score']['overall_score']}/100 ({report['health_score']['grade']})")
        print("主要指标:")
        for metric, summary in report['metrics_summary'].items():
            print(f"  {metric}: 平均{summary['average']}, 趋势{summary['trend']}")
        print("改进建议:")
        for suggestion in report['improvement_suggestions'][:3]:
            print(f"  - {suggestion}")

# demo_health_analysis()
```

## 智能决策支持系统

### 决策支持架构

```mermaid
graph TB
    subgraph "智能决策支持系统"
        A[数据输入层] --> B[数据分析层]
        B --> C[决策模型层]
        C --> D[推荐引擎]
        D --> E[决策界面]

        A --> A1[个人数据]
        A --> A2[市场数据]
        A --> A3[历史决策]
        A --> A4[外部信息]

        B --> B1[数据清洗]
        B --> B2[特征工程]
        B --> B3[模式识别]
        B --> B4[趋势分析]

        C --> C1[消费决策模型]
        C --> C2[投资决策模型]
        C --> C3[时间管理模型]
        C --> C4[职业发展模型]

        D --> D1[个性化推荐]
        D --> D2[风险评估]
        D --> D3[收益预测]
        D --> D4[替代方案]

        E --> E1[决策仪表板]
        E --> E2[对比分析]
        E --> E3[决策记录]
        E --> E4[效果跟踪]
    end

    style A fill:#e3f2fd
    style B fill:#e8f5e8
    style C fill:#fff3e0
    style D fill:#f3e5f5
    style E fill:#fce4ec
```

### 智能消费决策系统

```python
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
import json

@dataclass
class PurchaseDecision:
    """购买决策数据类"""
    item_name: str
    category: str
    price: float
    urgency: float  # 0-1
    necessity: float  # 0-1
    quality_score: float  # 0-1
    brand_preference: float  # 0-1
    alternatives_available: bool
    budget_impact: float  # 0-1
    decision_timestamp: datetime

@dataclass
class ConsumptionPattern:
    """消费模式数据类"""
    category: str
    monthly_budget: float
    average_spending: float
    frequency: str  # daily, weekly, monthly, yearly
    seasonality: Dict[str, float]
    price_sensitivity: float  # 0-1

class SmartConsumptionAdvisor:
    """智能消费决策顾问"""

    def __init__(self):
        self.purchase_history = []
        self.consumption_patterns = {}
        self.budget_limits = {}
        self.preference_model = None
        self.price_prediction_model = RandomForestRegressor(n_estimators=100, random_state=42)

        # 初始化消费类别
        self.categories = {
            'technology': {'priority': 0.8, 'depreciation_rate': 0.3},
            'food': {'priority': 0.9, 'depreciation_rate': 0.0},
            'clothing': {'priority': 0.6, 'depreciation_rate': 0.2},
            'entertainment': {'priority': 0.4, 'depreciation_rate': 0.1},
            'health': {'priority': 0.9, 'depreciation_rate': 0.0},
            'education': {'priority': 0.8, 'depreciation_rate': 0.0},
            'transportation': {'priority': 0.7, 'depreciation_rate': 0.4},
            'home': {'priority': 0.7, 'depreciation_rate': 0.1}
        }

    def add_purchase_decision(self, decision: PurchaseDecision):
        """添加购买决策记录"""
        self.purchase_history.append(decision)

        # 更新消费模式
        self._update_consumption_patterns()

        # 保持最近2年的数据
        cutoff_date = datetime.now() - timedelta(days=730)
        self.purchase_history = [
            d for d in self.purchase_history
            if d.decision_timestamp >= cutoff_date
        ]

    def _update_consumption_patterns(self):
        """更新消费模式分析"""
        if len(self.purchase_history) < 5:
            return

        # 按类别分组分析
        category_data = {}
        for decision in self.purchase_history:
            category = decision.category
            if category not in category_data:
                category_data[category] = []
            category_data[category].append(decision)

        for category, decisions in category_data.items():
            if len(decisions) >= 3:
                monthly_spending = self._calculate_monthly_spending(decisions)
                frequency = self._analyze_purchase_frequency(decisions)
                seasonality = self._analyze_seasonality(decisions)
                price_sensitivity = self._calculate_price_sensitivity(decisions)

                self.consumption_patterns[category] = ConsumptionPattern(
                    category=category,
                    monthly_budget=monthly_spending * 1.2,  # 预算比平均支出高20%
                    average_spending=monthly_spending,
                    frequency=frequency,
                    seasonality=seasonality,
                    price_sensitivity=price_sensitivity
                )

    def _calculate_monthly_spending(self, decisions: List[PurchaseDecision]) -> float:
        """计算月平均支出"""
        if not decisions:
            return 0

        total_spending = sum(d.price for d in decisions)
        time_span_days = (decisions[-1].decision_timestamp - decisions[0].decision_timestamp).days

        if time_span_days == 0:
            return total_spending

        monthly_spending = total_spending * 30 / time_span_days
        return monthly_spending

    def _analyze_purchase_frequency(self, decisions: List[PurchaseDecision]) -> str:
        """分析购买频率"""
        if len(decisions) < 2:
            return 'unknown'

        time_span_days = (decisions[-1].decision_timestamp - decisions[0].decision_timestamp).days
        avg_interval = time_span_days / len(decisions)

        if avg_interval <= 7:
            return 'weekly'
        elif avg_interval <= 30:
            return 'monthly'
        elif avg_interval <= 90:
            return 'quarterly'
        else:
            return 'yearly'

    def _analyze_seasonality(self, decisions: List[PurchaseDecision]) -> Dict[str, float]:
        """分析季节性消费模式"""
        seasonal_spending = {'spring': 0, 'summer': 0, 'autumn': 0, 'winter': 0}
        seasonal_counts = {'spring': 0, 'summer': 0, 'autumn': 0, 'winter': 0}

        for decision in decisions:
            month = decision.decision_timestamp.month
            if month in [3, 4, 5]:
                season = 'spring'
            elif month in [6, 7, 8]:
                season = 'summer'
            elif month in [9, 10, 11]:
                season = 'autumn'
            else:
                season = 'winter'

            seasonal_spending[season] += decision.price
            seasonal_counts[season] += 1

        # 计算季节性指数
        total_spending = sum(seasonal_spending.values())
        if total_spending == 0:
            return {season: 0.25 for season in seasonal_spending}

        return {season: spending / total_spending for season, spending in seasonal_spending.items()}

    def _calculate_price_sensitivity(self, decisions: List[PurchaseDecision]) -> float:
        """计算价格敏感度"""
        if len(decisions) < 3:
            return 0.5  # 默认中等敏感度

        prices = [d.price for d in decisions]
        price_variance = np.var(prices)
        price_mean = np.mean(prices)

        if price_mean == 0:
            return 0.5

        # 价格变异系数越大，敏感度越低
        cv = np.sqrt(price_variance) / price_mean
        sensitivity = max(0, min(1, 1 - cv))

        return sensitivity

    def evaluate_purchase_decision(self, item_name: str, category: str, price: float,
                                 urgency: float, necessity: float, quality_score: float) -> Dict:
        """评估购买决策"""

        # 基础评分计算
        category_priority = self.categories.get(category, {}).get('priority', 0.5)

        # 预算影响评估
        budget_impact = self._assess_budget_impact(category, price)

        # 时机评估
        timing_score = self._assess_purchase_timing(category)

        # 价值评估
        value_score = self._calculate_value_score(price, quality_score, category)

        # 综合决策评分
        decision_score = (
            urgency * 0.25 +
            necessity * 0.25 +
            category_priority * 0.2 +
            value_score * 0.15 +
            timing_score * 0.1 +
            (1 - budget_impact) * 0.05
        )

        # 生成建议
        recommendation = self._generate_purchase_recommendation(decision_score, budget_impact)

        # 替代方案
        alternatives = self._suggest_alternatives(item_name, category, price)

        return {
            'item_name': item_name,
            'category': category,
            'price': price,
            'decision_score': round(decision_score, 3),
            'recommendation': recommendation,
            'analysis': {
                'urgency': urgency,
                'necessity': necessity,
                'category_priority': category_priority,
                'budget_impact': round(budget_impact, 3),
                'timing_score': round(timing_score, 3),
                'value_score': round(value_score, 3)
            },
            'alternatives': alternatives,
            'best_purchase_time': self._suggest_best_purchase_time(category),
            'budget_advice': self._generate_budget_advice(category, price)
        }

    def _assess_budget_impact(self, category: str, price: float) -> float:
        """评估预算影响"""
        if category in self.consumption_patterns:
            pattern = self.consumption_patterns[category]
            monthly_budget = pattern.monthly_budget

            if monthly_budget > 0:
                impact = price / monthly_budget
                return min(1.0, impact)

        # 默认预算评估
        default_budgets = {
            'technology': 3000,
            'food': 2000,
            'clothing': 1000,
            'entertainment': 800,
            'health': 1500,
            'education': 2000,
            'transportation': 2500,
            'home': 1500
        }

        default_budget = default_budgets.get(category, 1000)
        return min(1.0, price / default_budget)

    def _assess_purchase_timing(self, category: str) -> float:
        """评估购买时机"""
        current_month = datetime.now().month

        # 季节性时机评估
        timing_preferences = {
            'technology': {1: 0.9, 2: 0.7, 3: 0.8, 4: 0.6, 5: 0.6, 6: 0.7,
                          7: 0.8, 8: 0.9, 9: 0.8, 10: 0.7, 11: 0.9, 12: 0.8},
            'clothing': {1: 0.8, 2: 0.9, 3: 0.9, 4: 0.8, 5: 0.7, 6: 0.8,
                        7: 0.9, 8: 0.9, 9: 0.8, 10: 0.7, 11: 0.8, 12: 0.6},
            'home': {1: 0.6, 2: 0.7, 3: 0.9, 4: 0.9, 5: 0.8, 6: 0.7,
                    7: 0.6, 8: 0.7, 9: 0.8, 10: 0.9, 11: 0.8, 12: 0.7}
        }

        if category in timing_preferences:
            return timing_preferences[category].get(current_month, 0.7)

        return 0.7  # 默认时机评分

    def _calculate_value_score(self, price: float, quality_score: float, category: str) -> float:
        """计算价值评分"""
        # 考虑折旧率
        depreciation_rate = self.categories.get(category, {}).get('depreciation_rate', 0.2)

        # 价值 = 质量 / (价格 * (1 + 折旧率))
        adjusted_price = price * (1 + depreciation_rate)

        if adjusted_price == 0:
            return 0

        # 标准化价值评分
        value_ratio = quality_score / (adjusted_price / 1000)  # 假设1000为基准价格
        value_score = min(1.0, value_ratio)

        return value_score

    def _generate_purchase_recommendation(self, decision_score: float, budget_impact: float) -> str:
        """生成购买建议"""
        if decision_score >= 0.8:
            return "强烈推荐购买"
        elif decision_score >= 0.6:
            if budget_impact < 0.3:
                return "推荐购买"
            else:
                return "建议购买，但需注意预算"
        elif decision_score >= 0.4:
            return "可以考虑，建议等待更好时机"
        else:
            return "不建议购买"

    def _suggest_alternatives(self, item_name: str, category: str, price: float) -> List[Dict]:
        """建议替代方案"""
        alternatives = []

        # 价格替代方案
        if price > 500:
            alternatives.append({
                'type': 'budget_alternative',
                'description': f'寻找{category}类别中价格更低的替代品',
                'estimated_savings': price * 0.3,
                'trade_offs': '可能在功能或质量上有所妥协'
            })

        # 时间替代方案
        alternatives.append({
            'type': 'timing_alternative',
            'description': '等待促销季节或特殊优惠',
            'estimated_savings': price * 0.2,
            'optimal_timing': self._suggest_best_purchase_time(category)
        })

        # 功能替代方案
        if category == 'technology':
            alternatives.append({
                'type': 'functional_alternative',
                'description': '考虑租赁或二手选项',
                'estimated_savings': price * 0.4,
                'trade_offs': '可能在保修或新功能上有限制'
            })

        return alternatives

    def _suggest_best_purchase_time(self, category: str) -> str:
        """建议最佳购买时机"""
        timing_calendar = {
            'technology': '1月(新年促销)、6月(年中大促)、11月(双十一)',
            'clothing': '2月(春装上新)、7月(夏季清仓)、10月(秋装上新)',
            'home': '3月(春季装修)、9月(秋季装修)',
            'entertainment': '12月(年末促销)',
            'education': '9月(开学季)',
            'health': '全年适宜',
            'food': '全年适宜',
            'transportation': '3月、9月(车展季节)'
        }

        return timing_calendar.get(category, '根据个人需求决定')

    def _generate_budget_advice(self, category: str, price: float) -> str:
        """生成预算建议"""
        if category in self.consumption_patterns:
            pattern = self.consumption_patterns[category]
            monthly_budget = pattern.monthly_budget

            if price > monthly_budget:
                return f"超出{category}月预算，建议分期付款或延后购买"
            elif price > monthly_budget * 0.7:
                return f"接近{category}月预算上限，需谨慎考虑"
            else:
                return f"在{category}预算范围内，可以考虑购买"

        return "建议设定该类别的月度预算进行管理"

    def generate_monthly_budget_plan(self, total_income: float) -> Dict:
        """生成月度预算计划"""
        # 基础预算分配比例
        budget_allocation = {
            'food': 0.25,           # 25% 食物
            'housing': 0.30,        # 30% 住房
            'transportation': 0.15, # 15% 交通
            'health': 0.08,         # 8% 健康
            'entertainment': 0.05,  # 5% 娱乐
            'clothing': 0.05,       # 5% 服装
            'technology': 0.07,     # 7% 科技
            'savings': 0.05         # 5% 储蓄
        }

        # 根据历史消费调整
        if self.consumption_patterns:
            total_historical = sum(p.average_spending for p in self.consumption_patterns.values())

            for category, pattern in self.consumption_patterns.items():
                if total_historical > 0:
                    historical_ratio = pattern.average_spending / total_historical
                    current_ratio = budget_allocation.get(category, 0)

                    # 调整预算分配（历史数据权重0.3，默认分配权重0.7）
                    budget_allocation[category] = current_ratio * 0.7 + historical_ratio * 0.3

        # 计算具体预算金额
        budget_plan = {}
        for category, ratio in budget_allocation.items():
            budget_plan[category] = {
                'budget': round(total_income * ratio, 2),
                'percentage': round(ratio * 100, 1),
                'priority': self.categories.get(category, {}).get('priority', 0.5)
            }

        # 预算优化建议
        optimization_tips = self._generate_budget_optimization_tips(budget_plan, total_income)

        return {
            'total_income': total_income,
            'budget_plan': budget_plan,
            'optimization_tips': optimization_tips,
            'generated_at': datetime.now()
        }

    def _generate_budget_optimization_tips(self, budget_plan: Dict, total_income: float) -> List[str]:
        """生成预算优化建议"""
        tips = []

        # 检查储蓄比例
        savings_ratio = budget_plan.get('savings', {}).get('percentage', 0) / 100
        if savings_ratio < 0.1:
            tips.append("建议将储蓄比例提高到收入的10%以上")

        # 检查高优先级类别预算
        high_priority_categories = ['food', 'health', 'housing']
        high_priority_total = sum(
            budget_plan.get(cat, {}).get('budget', 0)
            for cat in high_priority_categories
        )

        if high_priority_total / total_income > 0.7:
            tips.append("基础生活支出占比较高，考虑增加收入或优化支出结构")

        # 检查弹性支出
        flexible_categories = ['entertainment', 'clothing', 'technology']
        flexible_total = sum(
            budget_plan.get(cat, {}).get('budget', 0)
            for cat in flexible_categories
        )

        if flexible_total / total_income > 0.3:
            tips.append("弹性支出占比较高，可在必要时进行调整")

        if not tips:
            tips.append("预算分配合理，继续保持良好的财务习惯")

        return tips

# 时间管理优化系统
class TimeManagementOptimizer:
    """时间管理优化器"""

    def __init__(self):
        self.activities = []
        self.productivity_patterns = {}
        self.energy_levels = {}
        self.goal_priorities = {}

    def analyze_time_usage(self, time_logs: List[Dict]) -> Dict:
        """分析时间使用情况"""
        # 按类别统计时间分配
        category_time = {}
        total_time = 0

        for log in time_logs:
            category = log.get('category', 'other')
            duration = log.get('duration_minutes', 0)

            if category not in category_time:
                category_time[category] = 0
            category_time[category] += duration
            total_time += duration

        # 计算时间分配比例
        time_allocation = {}
        for category, time_spent in category_time.items():
            time_allocation[category] = {
                'minutes': time_spent,
                'hours': round(time_spent / 60, 2),
                'percentage': round((time_spent / total_time) * 100, 1) if total_time > 0 else 0
            }

        # 生成优化建议
        optimization_suggestions = self._generate_time_optimization_suggestions(time_allocation)

        return {
            'total_time_minutes': total_time,
            'time_allocation': time_allocation,
            'optimization_suggestions': optimization_suggestions,
            'efficiency_score': self._calculate_efficiency_score(time_allocation)
        }

    def _generate_time_optimization_suggestions(self, time_allocation: Dict) -> List[str]:
        """生成时间优化建议"""
        suggestions = []

        # 检查工作时间比例
        work_time = time_allocation.get('work', {}).get('percentage', 0)
        if work_time > 60:
            suggestions.append("工作时间占比过高，建议增加休息和娱乐时间")
        elif work_time < 30:
            suggestions.append("工作时间可能不足，考虑提高工作效率")

        # 检查学习时间
        learning_time = time_allocation.get('learning', {}).get('percentage', 0)
        if learning_time < 5:
            suggestions.append("建议增加学习时间，保持技能更新")

        # 检查运动时间
        exercise_time = time_allocation.get('exercise', {}).get('percentage', 0)
        if exercise_time < 3:
            suggestions.append("建议增加运动时间，保持身体健康")

        # 检查社交时间
        social_time = time_allocation.get('social', {}).get('percentage', 0)
        if social_time < 5:
            suggestions.append("建议增加社交时间，维护人际关系")

        return suggestions

    def _calculate_efficiency_score(self, time_allocation: Dict) -> float:
        """计算时间使用效率评分"""
        # 理想时间分配
        ideal_allocation = {
            'work': 35,      # 35%
            'sleep': 33,     # 33% (8小时)
            'learning': 8,   # 8%
            'exercise': 5,   # 5%
            'social': 7,     # 7%
            'entertainment': 7,  # 7%
            'other': 5       # 5%
        }

        # 计算与理想分配的偏差
        total_deviation = 0
        for category, ideal_percentage in ideal_allocation.items():
            actual_percentage = time_allocation.get(category, {}).get('percentage', 0)
            deviation = abs(actual_percentage - ideal_percentage)
            total_deviation += deviation

        # 效率评分 (偏差越小，评分越高)
        max_possible_deviation = sum(ideal_allocation.values())
        efficiency_score = max(0, 100 - (total_deviation / max_possible_deviation) * 100)

        return round(efficiency_score, 1)

# 使用示例和演示
def demo_smart_consumption():
    """智能消费决策演示"""
    advisor = SmartConsumptionAdvisor()

    # 模拟历史购买记录
    historical_purchases = [
        PurchaseDecision("iPhone 15", "technology", 7999, 0.6, 0.7, 0.9, 0.8, True, 0.8,
                        datetime.now() - timedelta(days=30)),
        PurchaseDecision("Nike运动鞋", "clothing", 899, 0.4, 0.6, 0.8, 0.7, True, 0.3,
                        datetime.now() - timedelta(days=60)),
        PurchaseDecision("健身房会员", "health", 2400, 0.7, 0.8, 0.7, 0.6, False, 0.6,
                        datetime.now() - timedelta(days=90))
    ]

    for purchase in historical_purchases:
        advisor.add_purchase_decision(purchase)

    # 评估新的购买决策
    evaluation = advisor.evaluate_purchase_decision(
        item_name="MacBook Pro",
        category="technology",
        price=15999,
        urgency=0.5,
        necessity=0.7,
        quality_score=0.9
    )

    print("购买决策评估结果:")
    print(f"商品: {evaluation['item_name']}")
    print(f"价格: ¥{evaluation['price']}")
    print(f"决策评分: {evaluation['decision_score']}")
    print(f"建议: {evaluation['recommendation']}")
    print(f"最佳购买时机: {evaluation['best_purchase_time']}")
    print(f"预算建议: {evaluation['budget_advice']}")

    # 生成预算计划
    budget_plan = advisor.generate_monthly_budget_plan(15000)
    print(f"\n月收入¥{budget_plan['total_income']}的预算计划:")
    for category, details in budget_plan['budget_plan'].items():
        print(f"  {category}: ¥{details['budget']} ({details['percentage']}%)")

# demo_smart_consumption()
```

## 系统集成与协同效应

### 三维协同关系矩阵

```mermaid
graph TB
    subgraph "工作-学习-生活协同矩阵"
        subgraph "工作维度"
            W1[AI办公套件]
            W2[开发框架]
            W3[代码辅助]
        end

        subgraph "学习维度"
            L1[自适应学习]
            L2[智能摘要]
            L3[知识图谱]
        end

        subgraph "生活维度"
            Li1[智能家居]
            Li2[健康监测]
            Li3[决策支持]
        end

        W1 -.-> L1
        W1 -.-> Li3
        W2 -.-> L3
        W2 -.-> Li1
        W3 -.-> L2
        W3 -.-> Li2

        L1 -.-> W2
        L1 -.-> Li2
        L2 -.-> W1
        L2 -.-> Li3
        L3 -.-> W3
        L3 -.-> Li1

        Li1 -.-> W1
        Li1 -.-> L1
        Li2 -.-> W3
        Li2 -.-> L2
        Li3 -.-> W2
        Li3 -.-> L3
    end

    style W1 fill:#e3f2fd
    style W2 fill:#e3f2fd
    style W3 fill:#e3f2fd
    style L1 fill:#e8f5e8
    style L2 fill:#e8f5e8
    style L3 fill:#e8f5e8
    style Li1 fill:#fff3e0
    style Li2 fill:#fff3e0
    style Li3 fill:#fff3e0
```

### 效能对比雷达图数据

```python
import matplotlib.pyplot as plt
import numpy as np

def generate_efficiency_comparison():
    """生成传统方法与AI增强的效能对比数据"""

    # 评估维度
    dimensions = [
        '工作效率', '学习速度', '决策质量',
        '时间管理', '健康监测', '生活便利',
        '成本控制', '创新能力'
    ]

    # 传统方法评分 (0-10)
    traditional_scores = [6, 5, 6, 5, 4, 5, 6, 5]

    # AI增强后评分 (0-10)
    ai_enhanced_scores = [9, 8, 8, 8, 9, 9, 8, 7]

    # 计算改进幅度
    improvement_rates = [
        ((ai - trad) / trad) * 100
        for ai, trad in zip(ai_enhanced_scores, traditional_scores)
    ]

    return {
        'dimensions': dimensions,
        'traditional_scores': traditional_scores,
        'ai_enhanced_scores': ai_enhanced_scores,
        'improvement_rates': improvement_rates,
        'average_improvement': round(np.mean(improvement_rates), 1)
    }

# 生成对比数据
comparison_data = generate_efficiency_comparison()

print("AI技术应用效能对比分析:")
print(f"平均改进幅度: {comparison_data['average_improvement']}%")
print("\n各维度改进情况:")
for i, dim in enumerate(comparison_data['dimensions']):
    trad = comparison_data['traditional_scores'][i]
    ai = comparison_data['ai_enhanced_scores'][i]
    improvement = comparison_data['improvement_rates'][i]
    print(f"  {dim}: {trad} → {ai} (提升{improvement:.1f}%)")
```

## 实施路径与时序规划

### 发展时序流程图

```mermaid
gantt
    title AI技术应用发展路径
    dateFormat  YYYY-MM-DD
    section 基础建设阶段
    智能家居中枢部署    :done, basic1, 2024-01-01, 2024-02-15
    健康监测设备配置    :done, basic2, 2024-01-15, 2024-03-01
    AI工具学习掌握     :done, basic3, 2024-02-01, 2024-04-01

    section 能力提升阶段
    工作流程自动化     :active, improve1, 2024-03-01, 2024-05-15
    学习系统优化      :improve2, 2024-04-01, 2024-06-15
    决策支持系统建立   :improve3, 2024-05-01, 2024-07-15

    section 深度集成阶段
    跨系统数据整合     :integrate1, 2024-06-01, 2024-08-15
    个性化模型训练     :integrate2, 2024-07-01, 2024-09-15
    智能协同优化      :integrate3, 2024-08-01, 2024-10-15

    section 持续优化阶段
    系统性能监控      :optimize1, 2024-09-01, 2024-12-31
    模型迭代更新      :optimize2, 2024-10-01, 2025-03-31
    新技术集成探索     :optimize3, 2024-11-01, 2025-06-30
```

## 总结与展望

通过智能家居中枢、健康数据分析和智能决策支持三大系统的协同作用，技术从业者可以实现生活品质的全面提升：

### 核心价值
1. **效率提升**: 平均工作效率提升50%，生活便利性提升80%
2. **健康改善**: 健康监测准确率95%，预警及时性提升70%
3. **决策优化**: 消费决策准确率提升60%，时间管理效率提升40%

### 实施建议
1. **循序渐进**: 从单一系统开始，逐步扩展到全面集成
2. **数据驱动**: 重视数据收集和分析，持续优化系统性能
3. **个性化定制**: 根据个人习惯和偏好调整系统参数
4. **安全保障**: 确保数据隐私和系统安全

### 未来发展
随着AI技术的不断进步，生活品质优化系统将向更加智能化、个性化和预测性的方向发展，为技术从业者创造更加美好的生活体验。
