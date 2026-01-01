"""
单进程 PPO 训练 Super Mario Bros - 精简版
专注于核心指标和稳定 TensorBoard 写入
"""

import os
import time
import traceback
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import argparse
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter
from src.env import create_train_env
from src.model import PPO

# 训练指令
# python train.py --world 1 --stage 1 --action_type simple --lr 0.0001 --gamma 0.9 --beta 0.01 --epsilon 0.2 --num_local_steps 512 --num_global_steps 5000000 --save_interval_episodes 1000 --saved_path my_trained_models --log_interval_episodes 500 --render --render_interval 10

def get_args():
    parser = argparse.ArgumentParser(description="PPO for Super Mario Bros - Single Process")
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--action_type", type=str, default="simple", choices=["right", "simple", "complex"])
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--gamma', type=float, default=0.9)
    parser.add_argument('--beta', type=float, default=0.01, help="entropy coefficient")
    parser.add_argument('--epsilon', type=float, default=0.2, help="PPO clip")
    parser.add_argument("--num_local_steps", type=int, default=512)
    parser.add_argument("--num_global_steps", type=int, default=int(5e6))
    parser.add_argument("--save_interval_episodes", type=int, default=1000, help="每多少局保存一次模型")
    parser.add_argument("--saved_path", type=str, default="my_trained_models", help="模型保存目录")
    parser.add_argument("--log_interval_episodes", type=int, default=10, help="每多少局记录一次TensorBoard日志")
    parser.add_argument("--render", action="store_true", help="开启游戏画面渲染")
    parser.add_argument("--render_interval", type=int, default=10, help="每多少局渲染一次游戏画面")
    return parser.parse_args()
    

def train(opt):
    """主训练函数"""
    # 初始化TensorBoard - 简化日志目录
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = Path("tensorboard_logs") / f"w{opt.world}_s{opt.stage}_{timestamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建writer，设置flush_secs为5秒以确保及时写入
    writer = SummaryWriter(log_dir=str(log_dir), flush_secs=5)
    
    print(f"🎮 开始训练: World {opt.world}-{opt.stage}")
    print(f"📊 TensorBoard 日志: {log_dir.absolute()}")
    
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚙️  设备: {device}")
    torch.manual_seed(123)
    if device.type == "cuda":
        torch.cuda.manual_seed(123)

    # 创建保存模型的目录结构
    save_dir = Path(opt.saved_path) / f"world_{opt.world}_stage_{opt.stage}"
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"💾 模型将保存至: {save_dir.absolute()}")

    # 动作空间选择
    if opt.action_type == "right":
        from gym_super_mario_bros.actions import RIGHT_ONLY as actions
    elif opt.action_type == "simple":
        from gym_super_mario_bros.actions import SIMPLE_MOVEMENT as actions
    else:
        from gym_super_mario_bros.actions import COMPLEX_MOVEMENT as actions
    print(f"🎯 动作空间: {opt.action_type} ({len(actions)} 个动作)")

    # 创建环境
    env = create_train_env(opt.world, opt.stage, actions)
    num_states = env.observation_space.shape[0]
    num_actions = len(actions)

    # 初始化模型
    model = PPO(num_states, num_actions).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)

    # 训练状态
    state = torch.from_numpy(env.reset()).float().to(device)
    global_step = 0
    episode = 0
    best_x_pos = 0
    best_score = 0
    total_reward = 0
    
    # 跟踪关键指标
    episode_rewards = []
    episode_lengths = []
    success_rate = []  # 是否到达旗子
    avg_reward_10 = 0  # 最近10个episode的平均奖励

    try:
        while global_step < opt.num_global_steps:
            episode += 1
            
            # 当前episode数据
            episode_data = {
                'states': [],
                'actions': [],
                'log_probs': [],
                'values': [],
                'rewards': [],
                'dones': [],
                'total_reward': 0,
                'x_pos': 0,
                'score': 0,
                'lives': 3,
                'flag_get': 0,
                'steps': 0
            }

            # 渲染控制
            render = opt.render and (episode % opt.render_interval == 0)
            if render:
                print(f"\n🎥 渲染 Episode {episode}")
                env.render()

            # 收集数据
            for _ in range(opt.num_local_steps):
                episode_data['states'].append(state)
                
                # 选择动作
                logits, value = model(state)
                prob = F.softmax(logits, dim=1)
                dist = Categorical(prob)
                action = dist.sample()
                log_prob = dist.log_prob(action)

                # 执行动作
                next_state, reward, done, info = env.step(action.item())
                next_state = torch.from_numpy(next_state).float().to(device)

                # 渲染
                if render:
                    env.render()
                    time.sleep(0.01)

                # 记录数据
                episode_data['actions'].append(action)
                episode_data['log_probs'].append(log_prob)
                episode_data['values'].append(value.squeeze(1))
                episode_data['rewards'].append(reward)
                episode_data['dones'].append(1.0 if done else 0.0)
                episode_data['total_reward'] += reward
                episode_data['steps'] += 1
                
                # 游戏指标
                episode_data['x_pos'] = max(episode_data['x_pos'], info.get('x_pos', 0))
                episode_data['score'] = max(episode_data['score'], info.get('score', 0))
                episode_data['lives'] = info.get('lives', 3)
                if info.get('flag_get', False):
                    episode_data['flag_get'] = 1
                    print(f"🚩 Episode {episode}: 到达旗子!")

                state = next_state
                global_step += 1

                if done:
                    state = torch.from_numpy(env.reset()).float().to(device)
                    break

            # 保存episode指标
            episode_rewards.append(episode_data['total_reward'])
            episode_lengths.append(episode_data['steps'])
            success_rate.append(episode_data['flag_get'])
            total_reward += episode_data['total_reward']
            
            # 更新最佳记录
            if episode_data['x_pos'] > best_x_pos:
                best_x_pos = episode_data['x_pos']
            if episode_data['score'] > best_score:
                best_score = episode_data['score']
            
            # 计算最近10个episode的平均奖励
            if len(episode_rewards) >= 10:
                avg_reward_10 = sum(episode_rewards[-10:]) / 10

            # PPO更新
            with torch.no_grad():
                _, next_value = model(state)
                next_value = next_value.squeeze(1)

            # 准备数据
            values = torch.cat(episode_data['values']).detach()
            log_probs_old = torch.cat(episode_data['log_probs']).detach()
            actions = torch.cat(episode_data['actions'])
            rewards = torch.tensor(episode_data['rewards'], dtype=torch.float32, device=device)
            dones = torch.tensor(episode_data['dones'], dtype=torch.float32, device=device)
            states_batch = torch.cat(episode_data['states'])

            # 计算GAE优势函数
            advantages = torch.zeros_like(rewards)
            gae = 0
            for t in reversed(range(len(rewards))):
                next_val = next_value if t == len(rewards)-1 else values[t+1]
                delta = rewards[t] + opt.gamma * next_val * (1 - dones[t]) - values[t]
                gae = delta + opt.gamma * gae
                advantages[t] = gae
            returns = advantages + values

            # 多次更新
            total_actor_loss = 0
            total_critic_loss = 0
            total_entropy_loss = 0
            num_updates = 0

            for _ in range(10):  # 10个epoch
                indices = torch.randperm(states_batch.size(0))
                for start in range(0, states_batch.size(0), 16):
                    batch_idx = indices[start:start+16]
                    
                    logits, value = model(states_batch[batch_idx])
                    prob = F.softmax(logits, dim=1)
                    dist = Categorical(prob)
                    new_log_prob = dist.log_prob(actions[batch_idx])
                    
                    ratio = torch.exp(new_log_prob - log_probs_old[batch_idx])
                    surr1 = ratio * advantages[batch_idx]
                    surr2 = torch.clamp(ratio, 1.0 - opt.epsilon, 1.0 + opt.epsilon) * advantages[batch_idx]
                    
                    actor_loss = -torch.min(surr1, surr2).mean()
                    critic_loss = F.smooth_l1_loss(value.squeeze(1), returns[batch_idx])
                    entropy_loss = dist.entropy().mean()
                    
                    loss = actor_loss + critic_loss - opt.beta * entropy_loss
                    
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    
                    # 累积损失
                    total_actor_loss += actor_loss.item()
                    total_critic_loss += critic_loss.item()
                    total_entropy_loss += entropy_loss.item()
                    num_updates += 1

            # TensorBoard日志写入--只记录核心指标
            # 「每局都写入 TensorBoard」, 需要保留每局的详细数据，才能让曲线平滑连续，避免离散
            if episode:
                # 1. 游戏表现指标
                writer.add_scalar("Game/Reward", episode_data['total_reward'], global_step)
                writer.add_scalar("Game/Avg_Reward_10", avg_reward_10, global_step)
                writer.add_scalar("Game/X_Position", episode_data['x_pos'], global_step)
                writer.add_scalar("Game/Best_X_Position", best_x_pos, global_step)
                writer.add_scalar("Game/Score", episode_data['score'], global_step)
                writer.add_scalar("Game/Best_Score", best_score, global_step)
                writer.add_scalar("Game/Flag_Get", episode_data['flag_get'], global_step)
                writer.add_scalar("Game/Success_Rate", 
                                 sum(success_rate[-20:])/len(success_rate[-20:]) if len(success_rate) >= 20 else 0,
                                 global_step)
                
                # 2. 训练指标
                if num_updates > 0:
                    writer.add_scalar("Loss/Actor", total_actor_loss/num_updates, global_step)
                    writer.add_scalar("Loss/Critic", total_critic_loss/num_updates, global_step)
                    writer.add_scalar("Loss/Entropy", total_entropy_loss/num_updates, global_step)
                    writer.add_scalar("Loss/Total", 
                                     (total_actor_loss+total_critic_loss-total_entropy_loss)/num_updates,
                                     global_step)
                                     
                # 3. 训练统计
                writer.add_scalar("Stats/Episode", episode, global_step)
                writer.add_scalar("Stats/Episode_Length", episode_data['steps'], global_step)
                writer.add_scalar("Stats/Total_Reward", total_reward, global_step)
                writer.add_scalar("Stats/Avg_Reward_per_Episode", total_reward/episode if episode>0 else 0, global_step)
                
                writer.flush()
                
                if episode % opt.log_interval_episodes == 0:
                    # 控制台输出
                    print(f"\n📈 Episode {episode} [步数: {global_step:,}]")
                    print(f"   奖励: {episode_data['total_reward']:.1f} | X位置: {episode_data['x_pos']} | 分数: {episode_data['score']}")
                    print(f"   最佳X: {best_x_pos} | 最佳分数: {best_score} | 到达旗子: {episode_data['flag_get']}")
                    if len(success_rate) >= 10:
                        print(f"   最近成功率: {sum(success_rate[-10:])/10:.1%} | 最近平均奖励: {avg_reward_10:.1f}")

            # 保存模型--按局数保存
            if episode % opt.save_interval_episodes == 0 and episode > 0:
                # 获取当前时间戳
                current_time = time.strftime("%Y%m%d_%H%M%S")
                model_path = save_dir / f"supermario_{global_step}_{current_time}.pth"
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'step': global_step,
                    'episode': episode,
                    'best_x': best_x_pos,
                    'best_score': best_score,
                    'avg_reward': avg_reward_10,
                }, model_path)
                print(f"💾 模型已保存: {model_path}")

    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        traceback.print_exc()
    finally:
        # 清理资源
        env.close()
        writer.close()
        print(f"\n✅ 训练完成!")
        print(f"  总episodes: {episode}")
        print(f"  总步数: {global_step}")
        print(f"  最佳X位置: {best_x_pos}")
        print(f"  最佳分数: {best_score}")
        print(f"  TensorBoard日志: tensorboard --logdir={log_dir.parent}")


if __name__ == "__main__":
    opt = get_args()
    train(opt)