"""
完整使用示例 - 演示如何使用模拟器和Mod系统
"""
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from core.config import SimulatorConfig, NetworkCondition, TopologyType, PropagationModel
from core.simulator import Simulator
from mod_system.mod_loader import mod_loader


def example_1_basic_paxos():
    """示例1: 基础Paxos共识"""
    print("\n" + "="*60)
    print("示例1: 基础Paxos共识 (理想网络)")
    print("="*60)
    
    # 1. 加载Mod
    mod_loader.add_mod_directory(str(project_root / "mods" / "consensus"))
    mod_loader.load_all_mods()
    
    # 2. 激活Paxos Mod
    mod_loader.set_active_policy("consensus", "paxos_basic")
    
    # 3. 创建配置
    config = SimulatorConfig()
    config.num_nodes = 5
    config.enable_detailed_logging = True
    
    # 4. 创建模拟器
    simulator = Simulator(config)
    
    # 5. 设置提案 (3个节点提议"Value A", 2个提议"Value B")
    proposals = ["Value A", "Value A", "Value A", "Value B", "Value B"]
    simulator.setup_nodes(proposals)
    
    # 6. 运行模拟
    result = simulator.run()
    
    # 7. 检查结果
    assert result.consensus_reached, "应该达成共识"
    assert result.final_consensus_value in ["Value A", "Value B"], "共识值应该是A或B"
    
    print(f"\n[OK] 共识成功: {result.final_consensus_value}")
    print(f"  延迟: {result.consensus_latency_ms} ms")
    print(f"  消息数: {result.total_messages_sent}")


def example_2_with_malicious_node():
    """示例2: 包含恶意节点的场景"""
    print("\n" + "="*60)
    print("示例2: Paxos对抗DoS攻击")
    print("="*60)
    
    # 加载恶意节点Mod
    mod_loader.add_mod_directory(str(project_root / "mods" / "malicious"))
    mod_loader.load_all_mods()
    
    # 激活Mod
    mod_loader.set_active_policy("consensus", "paxos_basic")
    mod_loader.set_active_policy("malicious", "dos_attack")
    
    # 配置
    config = SimulatorConfig()
    config.num_nodes = 5
    config.num_malicious_nodes = 1  # 1个恶意节点
    config.enable_detailed_logging = True
    
    # 设置恶意节点参数
    config.set_mod_config("dos_attack", {
        "max_attacks": 20  # 最多发送20次攻击
    })
    
    # 运行
    simulator = Simulator(config)
    proposals = ["Value A", "Value A", "Value A", "Value B", "Value B"]
    simulator.setup_nodes(proposals)
    result = simulator.run()
    
    # 即使有恶意节点,诚实节点仍应达成共识
    if result.consensus_reached:
        print(f"\n[OK] 共识成功 (抵御了攻击): {result.final_consensus_value}")
    else:
        print(f"\n[FAIL] 共识失败 (攻击成功)")
    
    print(f"  消息数: {result.total_messages_sent}")


def example_3_network_conditions():
    """示例3: 不同网络条件下的表现"""
    print("\n" + "="*60)
    print("示例3: 测试不同网络条件")
    print("="*60)
    
    test_cases = [
        ("理想网络", NetworkCondition(min_latency=10, max_latency=50)),
        ("高延迟", NetworkCondition(min_latency=100, max_latency=500)),
        ("丢包10%", NetworkCondition(min_latency=10, max_latency=100, packet_loss_rate=0.1)),
        ("不稳定", NetworkCondition(min_latency=50, max_latency=200, 
                                   packet_loss_rate=0.05, duplicate_rate=0.03)),
    ]
    
    results = []
    
    for test_name, network_condition in test_cases:
        config = SimulatorConfig()
        config.num_nodes = 5
        config.network_condition = network_condition
        config.enable_detailed_logging = False  # 减少输出
        
        simulator = Simulator(config)
        proposals = ["Value A"] * 3 + ["Value B"] * 2
        simulator.setup_nodes(proposals)
        result = simulator.run()
        
        results.append((test_name, result))
    
    # 打印对比
    print("\n网络条件对比:")
    print(f"{'条件':<15} {'成功':<8} {'延迟(ms)':<12} {'消息数':<10}")
    print("-" * 50)
    
    for test_name, result in results:
        status = "PASS" if result.consensus_reached else "FAIL"
        latency = result.consensus_latency_ms if result.consensus_reached else -1
        print(f"{test_name:<15} {status:<8} {latency:<12} {result.total_messages_sent:<10}")


def example_4_different_topologies():
    """示例4: 不同网络拓扑"""
    print("\n" + "="*60)
    print("示例4: 测试不同网络拓扑")
    print("="*60)
    
    topologies = [
        ("全连接", TopologyType.FULLY_CONNECTED),
        ("星型", TopologyType.STAR),
        ("P2P环形", TopologyType.P2P),
    ]
    
    for topo_name, topo_type in topologies:
        config = SimulatorConfig()
        config.num_nodes = 5
        config.topology = topo_type
        config.enable_detailed_logging = False
        
        simulator = Simulator(config)
        proposals = ["Value A"] * 3 + ["Value B"] * 2
        simulator.setup_nodes(proposals)
        result = simulator.run()
        
        status = "PASS" if result.consensus_reached else "FAIL"
        print(f"\n{topo_name}: {status}")
        print(f"  消息数: {result.total_messages_sent}")
        if result.consensus_reached:
            print(f"  延迟: {result.consensus_latency_ms} ms")


def example_5_event_hooks():
    """示例5: 使用事件钩子"""
    print("\n" + "="*60)
    print("示例5: 使用事件钩子监控")
    print("="*60)
    
    # 定义钩子函数
    message_count = {"send": 0, "process": 0}
    
    def count_send_message(msg):
        message_count["send"] += 1
        return True
    
    def count_process_message(node_id, msg):
        message_count["process"] += 1
        return True
    
    def on_consensus(node):
        if hasattr(node, 'final_value') and node.final_value:
            print(f"  [Hook] Node {node.node_id} reached consensus: {node.final_value}")
        return True
    
    # 注册钩子
    mod_loader.get_hooks().register("before_send_message", count_send_message)
    mod_loader.get_hooks().register("before_process_message", count_process_message)
    mod_loader.get_hooks().register("on_node_stopped", on_consensus)
    
    # 运行模拟
    config = SimulatorConfig()
    config.num_nodes = 5
    config.enable_detailed_logging = False
    
    simulator = Simulator(config)
    proposals = ["Value A"] * 3 + ["Value B"] * 2
    simulator.setup_nodes(proposals)
    result = simulator.run()
    
    # 打印统计
    print(f"\n钩子统计:")
    print(f"  发送消息次数: {message_count['send']}")
    print(f"  处理消息次数: {message_count['process']}")
    
    # 清理钩子
    mod_loader.get_hooks().clear_all()


def example_6_custom_topology():
    """示例6: 自定义网络拓扑"""
    print("\n" + "="*60)
    print("示例6: 自定义网络拓扑 (线性链)")
    print("="*60)
    
    config = SimulatorConfig()
    config.num_nodes = 5
    config.topology = TopologyType.CUSTOM
    
    # 创建线性链拓扑: 0 - 1 - 2 - 3 - 4
    config.custom_topology = [
        [False, True,  False, False, False],  # 0 -> 1
        [True,  False, True,  False, False],  # 1 -> 0, 2
        [False, True,  False, True,  False],  # 2 -> 1, 3
        [False, False, True,  False, True],   # 3 -> 2, 4
        [False, False, False, True,  False]   # 4 -> 3
    ]
    
    config.enable_detailed_logging = False
    
    simulator = Simulator(config)
    proposals = ["Value A"] * 3 + ["Value B"] * 2
    simulator.setup_nodes(proposals)
    result = simulator.run()
    
    if result.consensus_reached:
        print(f"\n[OK] 线性链拓扑达成共识: {result.final_consensus_value}")
    else:
        print(f"\n[FAIL] 线性链拓扑未达成共识")
    
    print(f"  消息数: {result.total_messages_sent} (比全连接少)")


def main():
    """运行所有示例"""
    print("\n" + "="*60)
    print("共识消息算法模拟器 - 使用示例")
    print("="*60)
    
    try:
        example_1_basic_paxos()
        example_2_with_malicious_node()
        example_3_network_conditions()
        example_4_different_topologies()
        example_5_event_hooks()
        example_6_custom_topology()
        
        print("\n" + "="*60)
        print("[OK] 所有示例运行完成!")
        print("="*60)
        
    except Exception as e:
        print(f"\n[ERROR] 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
