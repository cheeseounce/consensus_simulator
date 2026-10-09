"""
共识消息算法模拟器 - 主程序
支持动态加载Mod的可扩展架构
"""
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.config import SimulatorConfig, NetworkCondition, TopologyType, PropagationModel
from core.simulator import Simulator
from mod_system.mod_loader import mod_loader


def setup_mods():
    """初始化和加载所有Mod"""
    print("="*60)
    print("Initializing Mod System")
    print("="*60)
    
    # 添加Mod目录
    mods_dir = project_root / "mods"
    for subdir in ["consensus", "malicious", "network"]:
        mod_loader.add_mod_directory(str(mods_dir / subdir))
    
    # 加载所有Mod
    mod_loader.load_all_mods()
    
    # 列出已加载的Mod
    print("\nAvailable Mods:")
    for mod_type in ["consensus", "malicious", "propagation", "topology"]:
        mods = mod_loader.list_mods(mod_type)
        if mods:
            print(f"  {mod_type.capitalize()}:")
            for mod_id in mods:
                info = mod_loader.get_mod_info(mod_id)
                if info:
                    print(f"    - {info['name']} ({mod_id}) v{info['version']}")
    
    print("="*60 + "\n")


def create_test_config(test_name: str) -> SimulatorConfig:
    """创建测试配置"""
    config = SimulatorConfig()
    config.num_nodes = 5
    config.enable_detailed_logging = True
    
    if test_name == "ideal":
        config.network_condition = NetworkCondition(
            min_latency=10,
            max_latency=100,
            packet_loss_rate=0.0
        )
    
    elif test_name == "high_latency":
        config.network_condition = NetworkCondition(
            min_latency=100,
            max_latency=500,
            packet_loss_rate=0.0
        )
    
    elif test_name == "unreliable":
        config.network_condition = NetworkCondition(
            min_latency=10,
            max_latency=100,
            packet_loss_rate=0.1,
            duplicate_rate=0.05
        )
    
    elif test_name == "malicious":
        config.num_malicious_nodes = 1
        config.network_condition = NetworkCondition(
            min_latency=10,
            max_latency=100
        )
    
    elif test_name == "star_topology":
        config.topology = TopologyType.STAR
    
    elif test_name == "gossip":
        config.propagation_model = PropagationModel.GOSSIP
        config.gossip_fanout = 2
        config.gossip_ttl = 5
    
    return config


def run_test(test_name: str, consensus_mod_id: str, malicious_mod_id: str = None):
    """运行单个测试"""
    print(f"\n{'='*60}")
    print(f"Test: {test_name}")
    print(f"{'='*60}")
    
    # 设置激活的Mod
    if not mod_loader.set_active_policy("consensus", consensus_mod_id):
        raise RuntimeError(f"Unable to activate consensus Mod: {consensus_mod_id}")
    if malicious_mod_id:
        if not mod_loader.set_active_policy("malicious", malicious_mod_id):
            raise RuntimeError(f"Unable to activate malicious Mod: {malicious_mod_id}")
    else:
        mod_loader.clear_active_policy("malicious")
    
    # 创建配置
    config = create_test_config(test_name)
    if test_name == "defended":
        config.num_malicious_nodes = 1
        config.enable_defense = True
        config.defense_profile = "adaptive"
    
    # 创建模拟器
    simulator = Simulator(config)
    
    # 设置提案
    proposals = ["Value A", "Value A", "Value A", "Value B", "Value B"]
    simulator.setup_nodes(proposals)
    
    # 运行模拟
    result = simulator.run()
    
    return result


def run_all_tests():
    """运行所有测试用例"""
    tests = [
        ("ideal", "paxos_basic", None),
        ("high_latency", "paxos_basic", None),
        ("unreliable", "paxos_basic", None),
        ("malicious", "paxos_basic", "dos_attack"),
        ("defended", "paxos_basic", "dos_attack"),
        ("star_topology", "paxos_basic", None),
        ("gossip", "paxos_basic", None),
    ]
    
    results = []
    
    for test_name, consensus_mod, malicious_mod in tests:
        try:
            result = run_test(test_name, consensus_mod, malicious_mod)
            results.append((test_name, result))
        except Exception as e:
            print(f"Error in test {test_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # 打印汇总
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    for test_name, result in results:
        status = "PASS" if result.consensus_reached else "FAIL"
        print(f"{test_name:20s}: {status:8s} "
              f"(Latency: {result.consensus_latency_ms:4d}ms, "
              f"Messages: {result.total_messages_sent:4d})")
    
    print("="*60)


def interactive_mode():
    """交互模式 - 让用户选择Mod和配置"""
    print("\n" + "="*60)
    print("Interactive Mode")
    print("="*60)
    
    # 选择共识算法
    consensus_mods = mod_loader.list_mods("consensus")
    print("\nAvailable Consensus Algorithms:")
    for i, mod_id in enumerate(consensus_mods):
        info = mod_loader.get_mod_info(mod_id)
        print(f"  {i+1}. {info['name']} - {info['description']}")
    
    choice = int(input("\nSelect consensus algorithm (number): ")) - 1
    consensus_mod_id = consensus_mods[choice]
    
    # 选择是否使用恶意节点
    use_malicious = input("\nUse malicious nodes? (y/n): ").lower() == 'y'
    malicious_mod_id = None
    
    if use_malicious:
        malicious_mods = mod_loader.list_mods("malicious")
        print("\nAvailable Malicious Behaviors:")
        for i, mod_id in enumerate(malicious_mods):
            info = mod_loader.get_mod_info(mod_id)
            print(f"  {i+1}. {info['name']} - {info['description']}")
        
        choice = int(input("\nSelect malicious behavior (number): ")) - 1
        malicious_mod_id = malicious_mods[choice]
    
    # 选择测试场景
    print("\nAvailable Test Scenarios:")
    scenarios = ["ideal", "high_latency", "unreliable", "star_topology", "gossip"]
    if use_malicious:
        scenarios.extend(["malicious", "defended"])
    for i, scenario in enumerate(scenarios):
        print(f"  {i+1}. {scenario}")
    
    choice = int(input("\nSelect scenario (number): ")) - 1
    scenario = scenarios[choice]
    
    # 运行测试
    run_test(scenario, consensus_mod_id, malicious_mod_id)


def main():
    """主函数"""
    # 初始化Mod系统
    setup_mods()
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        if sys.argv[1] == "interactive":
            interactive_mode()
        elif sys.argv[1] == "list-mods":
            # 只列出Mod信息
            pass
        else:
            print(f"Unknown command: {sys.argv[1]}")
            print("Available commands: interactive, list-mods")
    else:
        # 默认运行所有测试
        run_all_tests()


if __name__ == "__main__":
    main()
