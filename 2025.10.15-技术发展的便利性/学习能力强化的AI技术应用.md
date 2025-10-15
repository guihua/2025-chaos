# 学习能力强化的AI技术应用

## 概述

在知识经济时代，持续学习能力是技术从业者保持竞争力的核心要素。人工智能技术为学习过程带来了革命性的变化，通过个性化推荐、智能分析、自适应调整等方式，显著提升学习效率和效果。本文档深入分析AI技术在学习能力强化方面的具体应用，为技术从业者提供系统性的学习能力提升方案。

## 1. 自适应学习平台与个性化推荐

### 1.1 智能学习路径规划

```mermaid
graph TD
    A[学习者画像分析] --> B[知识图谱构建]
    B --> C[能力评估测试]
    C --> D[个性化路径生成]
    D --> E[学习内容推荐]
    E --> F[进度跟踪监控]
    F --> G[动态调整优化]
    G --> H[效果评估反馈]
    H --> A

    subgraph "AI核心算法"
        I[协同过滤算法]
        J[深度学习模型]
        K[强化学习算法]
        L[知识图谱推理]
    end

    D --> I
    E --> J
    G --> K
    B --> L
```

### 1.2 自适应学习系统实现

```python
"""
自适应学习平台核心系统
基于AI技术的个性化学习路径规划与内容推荐
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import networkx as nx
from typing import Dict, List, Tuple, Optional
import json
from datetime import datetime, timedelta

class AdaptiveLearningPlatform:
    """自适应学习平台"""

    def __init__(self):
        self.knowledge_graph = nx.DiGraph()
        self.learner_profiles = {}
        self.learning_materials = {}
        self.learning_history = {}
        self.skill_assessments = {}

        # AI模型组件
        self.content_vectorizer = TfidfVectorizer(max_features=1000)
        self.recommendation_model = None
        self.difficulty_predictor = None

    def build_knowledge_graph(self, subjects: List[Dict]):
        """构建知识图谱"""
        for subject in subjects:
            # 添加知识节点
            self.knowledge_graph.add_node(
                subject['id'],
                name=subject['name'],
                difficulty=subject['difficulty'],
                prerequisites=subject.get('prerequisites', []),
                learning_time=subject.get('learning_time', 0),
                skills=subject.get('skills', [])
            )

            # 添加前置关系边
            for prereq in subject.get('prerequisites', []):
                self.knowledge_graph.add_edge(prereq, subject['id'],
                                            relation='prerequisite')

        return self.knowledge_graph

    def create_learner_profile(self, learner_id: str, initial_data: Dict):
        """创建学习者画像"""
        profile = {
            'learner_id': learner_id,
            'learning_style': initial_data.get('learning_style', 'visual'),
            'current_skills': initial_data.get('current_skills', {}),
            'learning_goals': initial_data.get('learning_goals', []),
            'time_availability': initial_data.get('time_availability', 60),  # 分钟/天
            'difficulty_preference': initial_data.get('difficulty_preference', 'medium'),
            'learning_pace': initial_data.get('learning_pace', 'normal'),
            'interests': initial_data.get('interests', []),
            'created_at': datetime.now(),
            'last_updated': datetime.now()
        }

        self.learner_profiles[learner_id] = profile
        return profile

    def assess_current_skills(self, learner_id: str, assessment_data: Dict) -> Dict:
        """技能评估"""
        assessment_result = {
            'learner_id': learner_id,
            'assessment_date': datetime.now(),
            'skill_scores': {},
            'knowledge_gaps': [],
            'strength_areas': [],
            'recommended_level': 'beginner'
        }

        # 分析技能水平
        total_score = 0
        skill_count = 0

        for skill, score in assessment_data.items():
            assessment_result['skill_scores'][skill] = score
            total_score += score
            skill_count += 1

            # 识别知识缺口
            if score < 60:
                assessment_result['knowledge_gaps'].append({
                    'skill': skill,
                    'current_score': score,
                    'target_score': 80,
                    'priority': 'high' if score < 40 else 'medium'
                })

            # 识别优势领域
            if score > 80:
                assessment_result['strength_areas'].append({
                    'skill': skill,
                    'score': score,
                    'potential': 'advanced'
                })

        # 确定推荐学习级别
        if skill_count > 0:
            avg_score = total_score / skill_count
            if avg_score >= 80:
                assessment_result['recommended_level'] = 'advanced'
            elif avg_score >= 60:
                assessment_result['recommended_level'] = 'intermediate'
            else:
                assessment_result['recommended_level'] = 'beginner'

        self.skill_assessments[learner_id] = assessment_result
        return assessment_result

    def generate_learning_path(self, learner_id: str) -> Dict:
        """生成个性化学习路径"""
        if learner_id not in self.learner_profiles:
            raise ValueError(f"学习者 {learner_id} 不存在")

        profile = self.learner_profiles[learner_id]
        assessment = self.skill_assessments.get(learner_id, {})

        # 分析学习目标
        learning_goals = profile['learning_goals']
        current_skills = profile['current_skills']
        knowledge_gaps = assessment.get('knowledge_gaps', [])

        # 生成学习路径
        learning_path = {
            'learner_id': learner_id,
            'path_id': f"path_{learner_id}_{datetime.now().strftime('%Y%m%d')}",
            'generated_at': datetime.now(),
            'total_estimated_time': 0,
            'phases': [],
            'milestones': []
        }

        # 第一阶段：基础补强
        foundation_phase = self._create_foundation_phase(knowledge_gaps, current_skills)
        if foundation_phase['modules']:
            learning_path['phases'].append(foundation_phase)
            learning_path['total_estimated_time'] += foundation_phase['estimated_time']

        # 第二阶段：核心技能发展
        core_phase = self._create_core_development_phase(learning_goals, assessment)
        if core_phase['modules']:
            learning_path['phases'].append(core_phase)
            learning_path['total_estimated_time'] += core_phase['estimated_time']

        # 第三阶段：高级应用
        advanced_phase = self._create_advanced_phase(learning_goals, profile)
        if advanced_phase['modules']:
            learning_path['phases'].append(advanced_phase)
            learning_path['total_estimated_time'] += advanced_phase['estimated_time']

        # 设置里程碑
        learning_path['milestones'] = self._create_milestones(learning_path['phases'])

        return learning_path

    def _create_foundation_phase(self, knowledge_gaps: List[Dict], current_skills: Dict) -> Dict:
        """创建基础补强阶段"""
        phase = {
            'phase_name': '基础补强阶段',
            'phase_id': 'foundation',
            'description': '补强基础知识，为后续学习打好基础',
            'estimated_time': 0,
            'modules': []
        }

        # 根据知识缺口创建学习模块
        for gap in knowledge_gaps:
            if gap['priority'] == 'high':
                module = {
                    'module_id': f"foundation_{gap['skill']}",
                    'module_name': f"{gap['skill']} 基础强化",
                    'skill_focus': gap['skill'],
                    'current_level': gap['current_score'],
                    'target_level': gap['target_score'],
                    'estimated_time': self._estimate_learning_time(
                        gap['current_score'], gap['target_score']
                    ),
                    'learning_materials': self._recommend_materials(
                        gap['skill'], 'foundation'
                    ),
                    'assessment_criteria': self._define_assessment_criteria(gap['skill'])
                }
                phase['modules'].append(module)
                phase['estimated_time'] += module['estimated_time']

        return phase

    def _create_core_development_phase(self, learning_goals: List[str], assessment: Dict) -> Dict:
        """创建核心技能发展阶段"""
        phase = {
            'phase_name': '核心技能发展',
            'phase_id': 'core_development',
            'description': '发展核心技能，达成学习目标',
            'estimated_time': 0,
            'modules': []
        }

        for goal in learning_goals:
            module = {
                'module_id': f"core_{goal}",
                'module_name': f"{goal} 核心技能",
                'skill_focus': goal,
                'estimated_time': 40,  # 小时
                'learning_materials': self._recommend_materials(goal, 'intermediate'),
                'practical_projects': self._suggest_projects(goal),
                'assessment_criteria': self._define_assessment_criteria(goal)
            }
            phase['modules'].append(module)
            phase['estimated_time'] += module['estimated_time']

        return phase

    def _create_advanced_phase(self, learning_goals: List[str], profile: Dict) -> Dict:
        """创建高级应用阶段"""
        phase = {
            'phase_name': '高级应用阶段',
            'phase_id': 'advanced_application',
            'description': '高级技能应用，实战项目练习',
            'estimated_time': 0,
            'modules': []
        }

        # 基于学习目标创建高级模块
        for goal in learning_goals:
            module = {
                'module_id': f"advanced_{goal}",
                'module_name': f"{goal} 高级应用",
                'skill_focus': goal,
                'estimated_time': 60,  # 小时
                'learning_materials': self._recommend_materials(goal, 'advanced'),
                'capstone_project': self._design_capstone_project(goal, profile),
                'assessment_criteria': self._define_assessment_criteria(goal, 'advanced')
            }
            phase['modules'].append(module)
            phase['estimated_time'] += module['estimated_time']

        return phase

    def _estimate_learning_time(self, current_score: float, target_score: float) -> int:
        """估算学习时间（小时）"""
        score_gap = target_score - current_score
        # 基础公式：每提升1分需要0.5小时
        base_time = score_gap * 0.5

        # 根据当前水平调整
        if current_score < 40:
            multiplier = 1.5  # 基础薄弱需要更多时间
        elif current_score < 60:
            multiplier = 1.2
        else:
            multiplier = 1.0

        return int(base_time * multiplier)

    def _recommend_materials(self, skill: str, level: str) -> List[Dict]:
        """推荐学习材料"""
        materials = {
            'python': {
                'foundation': [
                    {'type': 'video', 'title': 'Python基础语法', 'duration': 120, 'rating': 4.5},
                    {'type': 'book', 'title': 'Python编程从入门到实践', 'pages': 500, 'rating': 4.7},
                    {'type': 'practice', 'title': 'Python基础练习题', 'exercises': 50, 'rating': 4.3}
                ],
                'intermediate': [
                    {'type': 'video', 'title': 'Python高级特性', 'duration': 180, 'rating': 4.6},
                    {'type': 'project', 'title': 'Web爬虫项目', 'complexity': 'medium', 'rating': 4.4},
                    {'type': 'documentation', 'title': 'Python官方文档', 'sections': 20, 'rating': 4.8}
                ],
                'advanced': [
                    {'type': 'course', 'title': 'Python性能优化', 'duration': 240, 'rating': 4.7},
                    {'type': 'project', 'title': '分布式系统开发', 'complexity': 'high', 'rating': 4.5},
                    {'type': 'research', 'title': '最新Python特性研究', 'papers': 10, 'rating': 4.6}
                ]
            },
            'machine_learning': {
                'foundation': [
                    {'type': 'video', 'title': '机器学习基础概念', 'duration': 150, 'rating': 4.4},
                    {'type': 'book', 'title': '机器学习实战', 'pages': 400, 'rating': 4.6},
                    {'type': 'practice', 'title': '基础算法实现', 'exercises': 30, 'rating': 4.2}
                ],
                'intermediate': [
                    {'type': 'course', 'title': '深度学习专项课程', 'duration': 300, 'rating': 4.8},
                    {'type': 'project', 'title': '图像分类项目', 'complexity': 'medium', 'rating': 4.5},
                    {'type': 'framework', 'title': 'TensorFlow实战', 'tutorials': 25, 'rating': 4.7}
                ],
                'advanced': [
                    {'type': 'research', 'title': '最新论文研读', 'papers': 15, 'rating': 4.9},
                    {'type': 'project', 'title': 'AI系统架构设计', 'complexity': 'high', 'rating': 4.6},
                    {'type': 'competition', 'title': 'Kaggle竞赛参与', 'challenges': 5, 'rating': 4.8}
                ]
            }
        }

        return materials.get(skill, {}).get(level, [])

    def _suggest_projects(self, skill: str) -> List[Dict]:
        """建议实践项目"""
        projects = {
            'python': [
                {'name': '个人博客系统', 'difficulty': 'medium', 'duration': 20},
                {'name': '数据分析工具', 'difficulty': 'medium', 'duration': 15},
                {'name': 'API服务开发', 'difficulty': 'hard', 'duration': 25}
            ],
            'machine_learning': [
                {'name': '推荐系统开发', 'difficulty': 'hard', 'duration': 30},
                {'name': '自然语言处理应用', 'difficulty': 'hard', 'duration': 35},
                {'name': '计算机视觉项目', 'difficulty': 'hard', 'duration': 40}
            ]
        }

        return projects.get(skill, [])

    def _design_capstone_project(self, skill: str, profile: Dict) -> Dict:
        """设计顶点项目"""
        interests = profile.get('interests', [])

        capstone_projects = {
            'python': {
                'web_development': {
                    'title': '全栈Web应用开发',
                    'description': '开发一个完整的Web应用，包含前后端和数据库',
                    'duration': 80,
                    'deliverables': ['源代码', '部署文档', '用户手册', '技术报告']
                },
                'data_science': {
                    'title': '数据科学项目',
                    'description': '完整的数据分析项目，从数据收集到可视化展示',
                    'duration': 70,
                    'deliverables': ['数据集', '分析报告', '可视化仪表板', '预测模型']
                }
            },
            'machine_learning': {
                'computer_vision': {
                    'title': '智能视觉系统',
                    'description': '开发一个实用的计算机视觉应用',
                    'duration': 100,
                    'deliverables': ['模型代码', '训练数据', '性能评估', '部署方案']
                },
                'nlp': {
                    'title': '智能对话系统',
                    'description': '构建一个领域特定的智能对话机器人',
                    'duration': 90,
                    'deliverables': ['对话模型', '知识库', '用户界面', '评估报告']
                }
            }
        }

        # 根据兴趣选择项目
        skill_projects = capstone_projects.get(skill, {})
        for interest in interests:
            if interest in skill_projects:
                return skill_projects[interest]

        # 默认项目
        return list(skill_projects.values())[0] if skill_projects else {}

    def _define_assessment_criteria(self, skill: str, level: str = 'intermediate') -> Dict:
        """定义评估标准"""
        criteria = {
            'python': {
                'foundation': {
                    'theory_test': {'weight': 0.3, 'passing_score': 70},
                    'coding_exercises': {'weight': 0.5, 'passing_score': 75},
                    'project_submission': {'weight': 0.2, 'passing_score': 80}
                },
                'intermediate': {
                    'advanced_coding': {'weight': 0.4, 'passing_score': 75},
                    'project_quality': {'weight': 0.4, 'passing_score': 80},
                    'code_review': {'weight': 0.2, 'passing_score': 85}
                },
                'advanced': {
                    'system_design': {'weight': 0.3, 'passing_score': 80},
                    'performance_optimization': {'weight': 0.3, 'passing_score': 85},
                    'innovation_project': {'weight': 0.4, 'passing_score': 90}
                }
            }
        }

        return criteria.get(skill, {}).get(level, {})

    def _create_milestones(self, phases: List[Dict]) -> List[Dict]:
        """创建学习里程碑"""
        milestones = []
        cumulative_time = 0

        for i, phase in enumerate(phases):
            cumulative_time += phase['estimated_time']
            milestone = {
                'milestone_id': f"milestone_{i+1}",
                'title': f"完成{phase['phase_name']}",
                'description': phase['description'],
                'target_date': datetime.now() + timedelta(hours=cumulative_time),
                'completion_criteria': [
                    f"完成{phase['phase_name']}所有模块",
                    "通过阶段性评估",
                    "达到预期技能水平"
                ],
                'reward': self._define_milestone_reward(i+1)
            }
            milestones.append(milestone)

        return milestones

    def _define_milestone_reward(self, milestone_number: int) -> Dict:
        """定义里程碑奖励"""
        rewards = {
            1: {'type': 'badge', 'name': '基础达成者', 'points': 100},
            2: {'type': 'certificate', 'name': '核心技能认证', 'points': 300},
            3: {'type': 'expert_badge', 'name': '高级专家', 'points': 500}
        }

        return rewards.get(milestone_number, {'type': 'points', 'points': 50})

# 学习进度跟踪与分析
class LearningProgressTracker:
    """学习进度跟踪器"""

    def __init__(self):
        self.progress_data = {}
        self.learning_analytics = {}

    def track_learning_session(self, learner_id: str, session_data: Dict):
        """跟踪学习会话"""
        if learner_id not in self.progress_data:
            self.progress_data[learner_id] = []

        session = {
            'session_id': f"session_{len(self.progress_data[learner_id]) + 1}",
            'learner_id': learner_id,
            'start_time': session_data['start_time'],
            'end_time': session_data['end_time'],
            'duration': session_data['duration'],
            'module_id': session_data['module_id'],
            'activities': session_data.get('activities', []),
            'completion_rate': session_data.get('completion_rate', 0),
            'quiz_scores': session_data.get('quiz_scores', []),
            'engagement_level': session_data.get('engagement_level', 'medium'),
            'notes': session_data.get('notes', ''),
            'timestamp': datetime.now()
        }

        self.progress_data[learner_id].append(session)
        return session

    def analyze_learning_patterns(self, learner_id: str) -> Dict:
        """分析学习模式"""
        if learner_id not in self.progress_data:
            return {'error': '无学习数据'}

        sessions = self.progress_data[learner_id]

        # 学习时间分析
        total_time = sum(session['duration'] for session in sessions)
        avg_session_time = total_time / len(sessions) if sessions else 0

        # 学习频率分析
        dates = [session['start_time'].date() for session in sessions]
        unique_dates = len(set(dates))
        learning_frequency = len(sessions) / max(unique_dates, 1)

        # 完成率分析
        completion_rates = [session['completion_rate'] for session in sessions]
        avg_completion_rate = sum(completion_rates) / len(completion_rates) if completion_rates else 0

        # 测验成绩分析
        all_quiz_scores = []
        for session in sessions:
            all_quiz_scores.extend(session.get('quiz_scores', []))

        avg_quiz_score = sum(all_quiz_scores) / len(all_quiz_scores) if all_quiz_scores else 0

        # 学习效率分析
        efficiency_score = self._calculate_efficiency_score(sessions)

        # 学习建议
        recommendations = self._generate_learning_recommendations(
            avg_session_time, learning_frequency, avg_completion_rate, avg_quiz_score
        )

        analysis = {
            'learner_id': learner_id,
            'analysis_date': datetime.now(),
            'total_learning_time': total_time,
            'average_session_time': avg_session_time,
            'learning_frequency': learning_frequency,
            'average_completion_rate': avg_completion_rate,
            'average_quiz_score': avg_quiz_score,
            'efficiency_score': efficiency_score,
            'learning_streak': self._calculate_learning_streak(sessions),
            'preferred_learning_time': self._identify_preferred_time(sessions),
            'recommendations': recommendations
        }

        self.learning_analytics[learner_id] = analysis
        return analysis

    def _calculate_efficiency_score(self, sessions: List[Dict]) -> float:
        """计算学习效率分数"""
        if not sessions:
            return 0.0

        efficiency_factors = []

        for session in sessions:
            # 时间效率：完成率/时长
            time_efficiency = session['completion_rate'] / max(session['duration'], 1)

            # 质量效率：测验成绩
            quiz_scores = session.get('quiz_scores', [])
            quality_efficiency = sum(quiz_scores) / len(quiz_scores) if quiz_scores else 50

            # 参与度效率
            engagement_map = {'low': 30, 'medium': 60, 'high': 90}
            engagement_efficiency = engagement_map.get(session.get('engagement_level', 'medium'), 60)

            # 综合效率分数
            session_efficiency = (time_efficiency * 0.4 +
                                quality_efficiency * 0.4 +
                                engagement_efficiency * 0.2)
            efficiency_factors.append(session_efficiency)

        return sum(efficiency_factors) / len(efficiency_factors)

    def _calculate_learning_streak(self, sessions: List[Dict]) -> int:
        """计算学习连续天数"""
        if not sessions:
            return 0

        # 按日期排序
        dates = sorted(set(session['start_time'].date() for session in sessions))

        current_streak = 1
        max_streak = 1

        for i in range(1, len(dates)):
            if (dates[i] - dates[i-1]).days == 1:
                current_streak += 1
                max_streak = max(max_streak, current_streak)
            else:
                current_streak = 1

        return max_streak

    def _identify_preferred_time(self, sessions: List[Dict]) -> str:
        """识别偏好学习时间"""
        time_slots = {'morning': 0, 'afternoon': 0, 'evening': 0, 'night': 0}

        for session in sessions:
            hour = session['start_time'].hour
            if 6 <= hour < 12:
                time_slots['morning'] += 1
            elif 12 <= hour < 18:
                time_slots['afternoon'] += 1
            elif 18 <= hour < 22:
                time_slots['evening'] += 1
            else:
                time_slots['night'] += 1

        return max(time_slots, key=time_slots.get)

    def _generate_learning_recommendations(self, avg_session_time: float,
                                         learning_frequency: float,
                                         avg_completion_rate: float,
                                         avg_quiz_score: float) -> List[str]:
        """生成学习建议"""
        recommendations = []

        # 学习时间建议
        if avg_session_time < 30:
            recommendations.append("建议增加单次学习时间至30-45分钟，提高学习深度")
        elif avg_session_time > 90:
            recommendations.append("单次学习时间较长，建议分解为多个短时间段，提高专注度")

        # 学习频率建议
        if learning_frequency < 0.5:
            recommendations.append("学习频率偏低，建议每天至少安排一次学习时间")
        elif learning_frequency > 2:
            recommendations.append("学习频率很高，注意劳逸结合，避免学习疲劳")

        # 完成率建议
        if avg_completion_rate < 70:
            recommendations.append("学习完成率偏低，建议调整学习计划或降低单次学习量")
        elif avg_completion_rate > 95:
            recommendations.append("完成率很高，可以尝试更有挑战性的学习内容")

        # 测验成绩建议
        if avg_quiz_score < 70:
            recommendations.append("测验成绩需要提升，建议加强基础知识复习")
        elif avg_quiz_score > 90:
            recommendations.append("测验成绩优秀，可以尝试更高难度的挑战")

        return recommendations

# 使用示例
def demo_adaptive_learning():
    """自适应学习平台演示"""
    platform = AdaptiveLearningPlatform()
    tracker = LearningProgressTracker()

    # 1. 构建知识图谱
    subjects = [
        {
            'id': 'python_basics',
            'name': 'Python基础',
            'difficulty': 'beginner',
            'learning_time': 40,
            'skills': ['语法', '数据类型', '控制结构']
        },
        {
            'id': 'python_advanced',
            'name': 'Python高级',
            'difficulty': 'intermediate',
            'prerequisites': ['python_basics'],
            'learning_time': 60,
            'skills': ['面向对象', '装饰器', '生成器']
        },
        {
            'id': 'machine_learning',
            'name': '机器学习',
            'difficulty': 'advanced',
            'prerequisites': ['python_advanced'],
            'learning_time': 100,
            'skills': ['算法', '模型', '评估']
        }
    ]

    knowledge_graph = platform.build_knowledge_graph(subjects)
    print(f"知识图谱构建完成，包含 {len(knowledge_graph.nodes)} 个知识点")

    # 2. 创建学习者画像
    learner_profile = platform.create_learner_profile('learner_001', {
        'learning_style': 'hands_on',
        'current_skills': {'python': 30, 'machine_learning': 10},
        'learning_goals': ['python', 'machine_learning'],
        'time_availability': 120,
        'interests': ['data_science', 'web_development']
    })

    print(f"学习者画像创建完成：{learner_profile['learner_id']}")

    # 3. 技能评估
    assessment_result = platform.assess_current_skills('learner_001', {
        'python': 35,
        'machine_learning': 15,
        'data_analysis': 25,
        'web_development': 40
    })

    print(f"技能评估完成，推荐级别：{assessment_result['recommended_level']}")
    print(f"发现 {len(assessment_result['knowledge_gaps'])} 个知识缺口")

    # 4. 生成学习路径
    learning_path = platform.generate_learning_path('learner_001')
    print(f"学习路径生成完成，预计总时间：{learning_path['total_estimated_time']} 小时")
    print(f"包含 {len(learning_path['phases'])} 个学习阶段")

    # 5. 模拟学习进度跟踪
    import random
    for i in range(10):
        session_data = {
            'start_time': datetime.now() - timedelta(days=10-i),
            'end_time': datetime.now() - timedelta(days=10-i, hours=-2),
            'duration': random.randint(30, 120),
            'module_id': f"module_{random.randint(1, 3)}",
            'completion_rate': random.randint(60, 100),
            'quiz_scores': [random.randint(60, 95) for _ in range(3)],
            'engagement_level': random.choice(['medium', 'high', 'low'])
        }
        tracker.track_learning_session('learner_001', session_data)

    # 6. 分析学习模式
    analysis = tracker.analyze_learning_patterns('learner_001')
    print(f"\n学习分析结果：")
    print(f"总学习时间：{analysis['total_learning_time']} 分钟")
    print(f"平均完成率：{analysis['average_completion_rate']:.1f}%")
    print(f"效率分数：{analysis['efficiency_score']:.1f}")
    print(f"学习建议数量：{len(analysis['recommendations'])}")

if __name__ == "__main__":
    demo_adaptive_learning()
```

## 2. NLP技术在技术文档处理中的应用

### 2.1 智能文档摘要与重点提取

```mermaid
graph LR
    A[技术文档输入] --> B[文本预处理]
    B --> C[语义分析]
    C --> D[关键信息提取]
    D --> E[重要性评分]
    E --> F[智能摘要生成]
    F --> G[重点标注]
    G --> H[结构化输出]

    subgraph "NLP核心技术"
        I[BERT模型]
        J[TextRank算法]
        K[命名实体识别]
        L[关键词提取]
    end

    C --> I
    D --> J
    D --> K
    E --> L
```

### 2.2 技术文档智能处理系统

```python
"""
技术文档智能处理系统
基于NLP技术的文档摘要、重点提取和知识图谱构建
"""

import re
import nltk
import spacy
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline, AutoTokenizer, AutoModel
import networkx as nx
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional
import torch

class TechnicalDocumentProcessor:
    """技术文档处理器"""

    def __init__(self):
        # 加载NLP模型
        self.nlp = spacy.load("en_core_web_sm")
        self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        self.bert_model = AutoModel.from_pretrained('bert-base-uncased')

        # 技术领域词汇库
        self.tech_keywords = {
            'programming': ['function', 'class', 'method', 'variable', 'algorithm', 'data structure'],
            'machine_learning': ['model', 'training', 'neural network', 'deep learning', 'feature'],
            'web_development': ['frontend', 'backend', 'API', 'database', 'framework'],
            'data_science': ['analysis', 'visualization', 'statistics', 'dataset', 'correlation']
        }

        # 文档结构模式
        self.structure_patterns = {
            'heading': r'^#{1,6}\s+(.+)$',
            'code_block': r'```[\s\S]*?```',
            'inline_code': r'`[^`]+`',
            'list_item': r'^\s*[-*+]\s+(.+)$',
            'numbered_list': r'^\s*\d+\.\s+(.+)$'
        }

    def extract_document_structure(self, text: str) -> Dict:
        """提取文档结构"""
        lines = text.split('\n')
        structure = {
            'headings': [],
            'code_blocks': [],
            'lists': [],
            'paragraphs': []
        }

        current_section = None
        current_paragraph = []

        for i, line in enumerate(lines):
            line = line.strip()

            # 提取标题
            heading_match = re.match(self.structure_patterns['heading'], line)
            if heading_match:
                level = len(line.split()[0])  # 计算#的数量
                structure['headings'].append({
                    'level': level,
                    'text': heading_match.group(1),
                    'line_number': i + 1
                })
                current_section = heading_match.group(1)

                # 保存之前的段落
                if current_paragraph:
                    structure['paragraphs'].append({
                        'section': current_section,
                        'content': ' '.join(current_paragraph),
                        'start_line': i - len(current_paragraph) + 1
                    })
                    current_paragraph = []
                continue

            # 提取代码块
            if line.startswith('```'):
                # 找到代码块结束
                code_content = []
                j = i + 1
                while j < len(lines) and not lines[j].strip().startswith('```'):
                    code_content.append(lines[j])
                    j += 1

                if j < len(lines):  # 找到了结束标记
                    structure['code_blocks'].append({
                        'content': '\n'.join(code_content),
                        'start_line': i + 1,
                        'end_line': j + 1,
                        'section': current_section
                    })
                continue

            # 提取列表项
            list_match = re.match(self.structure_patterns['list_item'], line)
            numbered_match = re.match(self.structure_patterns['numbered_list'], line)

            if list_match or numbered_match:
                item_text = list_match.group(1) if list_match else numbered_match.group(1)
                structure['lists'].append({
                    'type': 'unordered' if list_match else 'ordered',
                    'text': item_text,
                    'line_number': i + 1,
                    'section': current_section
                })
                continue

            # 收集段落内容
            if line and not line.startswith('#'):
                current_paragraph.append(line)

        # 保存最后的段落
        if current_paragraph:
            structure['paragraphs'].append({
                'section': current_section,
                'content': ' '.join(current_paragraph),
                'start_line': len(lines) - len(current_paragraph) + 1
            })

        return structure

    def extract_key_concepts(self, text: str, domain: str = 'programming') -> List[Dict]:
        """提取关键概念"""
        doc = self.nlp(text)

        # 提取命名实体
        entities = []
        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'label': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char,
                'confidence': 1.0  # spaCy不直接提供置信度
            })

        # 提取技术关键词
        domain_keywords = self.tech_keywords.get(domain, [])
        found_keywords = []

        text_lower = text.lower()
        for keyword in domain_keywords:
            if keyword.lower() in text_lower:
                # 计算关键词重要性
                frequency = text_lower.count(keyword.lower())
                importance = min(frequency / 10, 1.0)  # 归一化到0-1

                found_keywords.append({
                    'keyword': keyword,
                    'frequency': frequency,
                    'importance': importance,
                    'category': domain
                })

        # 使用TF-IDF提取重要短语
        sentences = [sent.text for sent in doc.sents]
        if len(sentences) > 1:
            vectorizer = TfidfVectorizer(ngram_range=(1, 3), max_features=50)
            tfidf_matrix = vectorizer.fit_transform(sentences)
            feature_names = vectorizer.get_feature_names_out()

            # 获取平均TF-IDF分数
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            top_indices = np.argsort(mean_scores)[-10:]  # 取前10个

            tfidf_phrases = []
            for idx in top_indices:
                if mean_scores[idx] > 0:
                    tfidf_phrases.append({
                        'phrase': feature_names[idx],
                        'tfidf_score': mean_scores[idx],
                        'type': 'tfidf_phrase'
                    })
        else:
            tfidf_phrases = []

        return {
            'entities': entities,
            'domain_keywords': found_keywords,
            'important_phrases': tfidf_phrases
        }

    def generate_intelligent_summary(self, text: str, max_length: int = 150) -> Dict:
        """生成智能摘要"""
        # 文本预处理
        cleaned_text = self._clean_text_for_summary(text)

        if len(cleaned_text.split()) < 50:
            return {
                'summary': cleaned_text,
                'method': 'original',
                'compression_ratio': 1.0
            }

        try:
            # 使用BART模型生成摘要
            summary_result = self.summarizer(
                cleaned_text,
                max_length=max_length,
                min_length=30,
                do_sample=False
            )

            generated_summary = summary_result[0]['summary_text']

            # 计算压缩比
            original_words = len(cleaned_text.split())
            summary_words = len(generated_summary.split())
            compression_ratio = summary_words / original_words

            return {
                'summary': generated_summary,
                'method': 'transformer',
                'compression_ratio': compression_ratio,
                'original_length': original_words,
                'summary_length': summary_words
            }

        except Exception as e:
            # 降级到提取式摘要
            return self._extractive_summary(cleaned_text, max_length)

    def _clean_text_for_summary(self, text: str) -> str:
        """清理文本用于摘要生成"""
        # 移除代码块
        text = re.sub(r'```[\s\S]*?```', '', text)

        # 移除行内代码
        text = re.sub(r'`[^`]+`', '', text)

        # 移除Markdown标记
        text = re.sub(r'#{1,6}\s+', '', text)
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^*]+)\*', r'\1', text)

        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)

        return text.strip()

    def _extractive_summary(self, text: str, max_length: int) -> Dict:
        """提取式摘要（备用方法）"""
        doc = self.nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10]

        if not sentences:
            return {
                'summary': text[:max_length],
                'method': 'truncation',
                'compression_ratio': max_length / len(text.split())
            }

        # 计算句子重要性
        sentence_scores = self._calculate_sentence_importance(sentences)

        # 选择最重要的句子
        sorted_sentences = sorted(
            zip(sentences, sentence_scores),
            key=lambda x: x[1],
            reverse=True
        )

        summary_sentences = []
        current_length = 0
        target_words = max_length

        for sentence, score in sorted_sentences:
            sentence_words = len(sentence.split())
            if current_length + sentence_words <= target_words:
                summary_sentences.append(sentence)
                current_length += sentence_words

            if current_length >= target_words * 0.8:  # 达到目标长度的80%即可
                break

        summary = ' '.join(summary_sentences)

        return {
            'summary': summary,
            'method': 'extractive',
            'compression_ratio': len(summary.split()) / len(text.split()),
            'sentence_count': len(summary_sentences)
        }

    def _calculate_sentence_importance(self, sentences: List[str]) -> List[float]:
        """计算句子重要性分数"""
        if len(sentences) <= 1:
            return [1.0] * len(sentences)

        # 使用TF-IDF计算句子相似度
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(sentences)

        # 计算句子间相似度
        similarity_matrix = cosine_similarity(tfidf_matrix)

        # 使用PageRank算法计算重要性
        nx_graph = nx.from_numpy_array(similarity_matrix)
        scores = nx.pagerank(nx_graph)

        return [scores[i] for i in range(len(sentences))]

    def highlight_important_content(self, text: str, concepts: Dict) -> Dict:
        """标注重要内容"""
        highlighted_text = text
        annotations = []

        # 标注实体
        for entity in concepts['entities']:
            start, end = entity['start'], entity['end']
            entity_text = entity['text']
            label = entity['label']

            # 添加标注信息
            annotations.append({
                'type': 'entity',
                'text': entity_text,
                'label': label,
                'start': start,
                'end': end,
                'importance': 'high'
            })

        # 标注关键词
        for keyword_info in concepts['domain_keywords']:
            keyword = keyword_info['keyword']
            importance = keyword_info['importance']

            # 在文本中查找关键词位置
            pattern = re.compile(re.escape(keyword), re.IGNORECASE)
            for match in pattern.finditer(text):
                annotations.append({
                    'type': 'keyword',
                    'text': keyword,
                    'start': match.start(),
                    'end': match.end(),
                    'importance': 'high' if importance > 0.7 else 'medium',
                    'category': keyword_info['category']
                })

        # 标注重要短语
        for phrase_info in concepts['important_phrases']:
            phrase = phrase_info['phrase']
            score = phrase_info['tfidf_score']

            pattern = re.compile(re.escape(phrase), re.IGNORECASE)
            for match in pattern.finditer(text):
                annotations.append({
                    'type': 'phrase',
                    'text': phrase,
                    'start': match.start(),
                    'end': match.end(),
                    'importance': 'high' if score > 0.3 else 'medium',
                    'tfidf_score': score
                })

        # 按位置排序标注
        annotations.sort(key=lambda x: x['start'])

        return {
            'original_text': text,
            'annotations': annotations,
            'highlighted_count': len(annotations)
        }

    def build_knowledge_graph(self, documents: List[Dict]) -> nx.DiGraph:
        """构建知识图谱"""
        kg = nx.DiGraph()

        # 收集所有概念
        all_concepts = {}
        concept_cooccurrence = defaultdict(int)

        for doc in documents:
            doc_concepts = self.extract_key_concepts(doc['content'], doc.get('domain', 'programming'))

            # 添加概念节点
            doc_concept_list = []

            # 处理实体
            for entity in doc_concepts['entities']:
                concept_name = entity['text'].lower()
                if concept_name not in all_concepts:
                    all_concepts[concept_name] = {
                        'type': 'entity',
                        'label': entity['label'],
                        'frequency': 0,
                        'documents': set()
                    }

                all_concepts[concept_name]['frequency'] += 1
                all_concepts[concept_name]['documents'].add(doc['id'])
                doc_concept_list.append(concept_name)

            # 处理关键词
            for keyword_info in doc_concepts['domain_keywords']:
                concept_name = keyword_info['keyword'].lower()
                if concept_name not in all_concepts:
                    all_concepts[concept_name] = {
                        'type': 'keyword',
                        'category': keyword_info['category'],
                        'frequency': 0,
                        'documents': set()
                    }

                all_concepts[concept_name]['frequency'] += keyword_info['frequency']
                all_concepts[concept_name]['documents'].add(doc['id'])
                doc_concept_list.append(concept_name)

            # 计算概念共现
            for i, concept1 in enumerate(doc_concept_list):
                for concept2 in doc_concept_list[i+1:]:
                    if concept1 != concept2:
                        pair = tuple(sorted([concept1, concept2]))
                        concept_cooccurrence[pair] += 1

        # 添加节点到图中
        for concept, info in all_concepts.items():
            kg.add_node(concept, **info)

        # 添加边（基于共现关系）
        for (concept1, concept2), cooccurrence in concept_cooccurrence.items():
            if cooccurrence >= 2:  # 至少共现2次
                weight = cooccurrence / len(documents)  # 归一化权重
                kg.add_edge(concept1, concept2, weight=weight, relation='cooccurs')

        return kg

    def generate_learning_notes(self, text: str, structure: Dict, concepts: Dict) -> Dict:
        """生成学习笔记"""
        notes = {
            'title': self._extract_title(structure),
            'summary': self.generate_intelligent_summary(text)['summary'],
            'key_points': [],
            'code_examples': [],
            'important_concepts': [],
            'questions_for_review': [],
            'related_topics': []
        }

        # 提取要点
        for heading in structure['headings']:
            if heading['level'] <= 3:  # 只考虑主要标题
                notes['key_points'].append({
                    'title': heading['text'],
                    'level': heading['level'],
                    'line': heading['line_number']
                })

        # 提取代码示例
        for code_block in structure['code_blocks']:
            if len(code_block['content'].strip()) > 10:
                notes['code_examples'].append({
                    'code': code_block['content'],
                    'section': code_block['section'],
                    'description': self._generate_code_description(code_block['content'])
                })

        # 整理重要概念
        for entity in concepts['entities']:
            if entity['label'] in ['PERSON', 'ORG', 'PRODUCT', 'TECHNOLOGY']:
                notes['important_concepts'].append({
                    'concept': entity['text'],
                    'type': entity['label'],
                    'context': 'entity'
                })

        for keyword_info in concepts['domain_keywords']:
            if keyword_info['importance'] > 0.5:
                notes['important_concepts'].append({
                    'concept': keyword_info['keyword'],
                    'importance': keyword_info['importance'],
                    'category': keyword_info['category'],
                    'context': 'domain_keyword'
                })

        # 生成复习问题
        notes['questions_for_review'] = self._generate_review_questions(
            notes['key_points'], notes['important_concepts']
        )

        # 建议相关主题
        notes['related_topics'] = self._suggest_related_topics(concepts)

        return notes

    def _extract_title(self, structure: Dict) -> str:
        """提取文档标题"""
        headings = structure['headings']
        if headings:
            # 找到第一个一级标题
            for heading in headings:
                if heading['level'] == 1:
                    return heading['text']
            # 如果没有一级标题，返回第一个标题
            return headings[0]['text']
        return "未命名文档"

    def _generate_code_description(self, code: str) -> str:
        """生成代码描述"""
        # 简单的代码分析
        lines = code.strip().split('\n')

        if not lines:
            return "空代码块"

        # 检测编程语言特征
        if any('def ' in line for line in lines):
            return "Python函数定义"
        elif any('function' in line for line in lines):
            return "JavaScript函数"
        elif any('class ' in line for line in lines):
            return "类定义"
        elif any('import ' in line or 'from ' in line for line in lines):
            return "导入语句"
        else:
            return f"代码示例 ({len(lines)} 行)"

    def _generate_review_questions(self, key_points: List[Dict], concepts: List[Dict]) -> List[str]:
        """生成复习问题"""
        questions = []

        # 基于要点生成问题
        for point in key_points[:5]:  # 限制数量
            questions.append(f"请解释：{point['title']}")

        # 基于重要概念生成问题
        for concept in concepts[:3]:
            if concept['context'] == 'domain_keyword':
                questions.append(f"什么是{concept['concept']}？它在{concept['category']}中的作用是什么？")

        return questions

    def _suggest_related_topics(self, concepts: Dict) -> List[str]:
        """建议相关主题"""
        related_topics = set()

        # 基于领域关键词建议
        for keyword_info in concepts['domain_keywords']:
            category = keyword_info['category']
            keyword = keyword_info['keyword']

            # 根据类别建议相关主题
            if category == 'programming':
                related_topics.update(['算法设计', '数据结构', '代码优化'])
            elif category == 'machine_learning':
                related_topics.update(['深度学习', '特征工程', '模型评估'])
            elif category == 'web_development':
                related_topics.update(['前端框架', '后端架构', 'API设计'])

        return list(related_topics)[:5]  # 限制数量

# 使用示例
def demo_document_processor():
    """文档处理器演示"""
    processor = TechnicalDocumentProcessor()

    # 示例技术文档
    sample_document = """
# Python机器学习入门

## 概述
机器学习是人工智能的一个重要分支，它使计算机能够在没有明确编程的情况下学习。

## 基础概念

### 监督学习
监督学习使用标记的训练数据来学习映射函数。

```python
from sklearn.linear_model import LinearRegression
import numpy as np

# 创建线性回归模型
model = LinearRegression()
X = np.array([[1], [2], [3], [4]])
y = np.array([2, 4, 6, 8])

# 训练模型
model.fit(X, y)
```

### 无监督学习
无监督学习从未标记的数据中发现隐藏的模式。

- 聚类算法
- 降维技术
- 异常检测

## 实践应用
机器学习在各个领域都有广泛应用，包括：
1. 图像识别
2. 自然语言处理
3. 推荐系统
"""

    print("=== 技术文档智能处理演示 ===\n")

    # 1. 提取文档结构
    structure = processor.extract_document_structure(sample_document)
    print(f"1. 文档结构分析:")
    print(f"   标题数量: {len(structure['headings'])}")
    print(f"   代码块数量: {len(structure['code_blocks'])}")
    print(f"   列表项数量: {len(structure['lists'])}")
    print(f"   段落数量: {len(structure['paragraphs'])}\n")

    # 2. 提取关键概念
    concepts = processor.extract_key_concepts(sample_document, 'machine_learning')
    print(f"2. 关键概念提取:")
    print(f"   实体数量: {len(concepts['entities'])}")
    print(f"   领域关键词: {len(concepts['domain_keywords'])}")
    print(f"   重要短语: {len(concepts['important_phrases'])}\n")

    # 3. 生成智能摘要
    summary_result = processor.generate_intelligent_summary(sample_document)
    print(f"3. 智能摘要:")
    print(f"   摘要方法: {summary_result['method']}")
    print(f"   压缩比: {summary_result['compression_ratio']:.2f}")
    print(f"   摘要内容: {summary_result['summary'][:100]}...\n")

    # 4. 标注重要内容
    highlights = processor.highlight_important_content(sample_document, concepts)
    print(f"4. 重要内容标注:")
    print(f"   标注数量: {highlights['highlighted_count']}\n")

    # 5. 生成学习笔记
    notes = processor.generate_learning_notes(sample_document, structure, concepts)
    print(f"5. 学习笔记生成:")
    print(f"   标题: {notes['title']}")
    print(f"   要点数量: {len(notes['key_points'])}")
    print(f"   代码示例: {len(notes['code_examples'])}")
    print(f"   复习问题: {len(notes['questions_for_review'])}")
    print(f"   相关主题: {len(notes['related_topics'])}")

if __name__ == "__main__":
    demo_document_processor()
```

## 3. 机器学习驱动的个性化学习优化

### 3.1 学习曲线动态优化

```mermaid
graph TD
    A[学习数据收集] --> B[学习行为分析]
    B --> C[能力模
