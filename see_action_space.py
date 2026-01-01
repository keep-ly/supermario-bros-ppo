from gym_super_mario_bros.actions import RIGHT_ONLY, SIMPLE_MOVEMENT, COMPLEX_MOVEMENT

# 输出各动作类型的数量（维度）
print(f"RIGHT_ONLY 动作数量: {len(RIGHT_ONLY)}")
print(f"SIMPLE_MOVEMENT 动作数量: {len(SIMPLE_MOVEMENT)}")
print(f"COMPLEX_MOVEMENT 动作数量: {len(COMPLEX_MOVEMENT)}")

# 可选:输出具体动作列表
print("\nRIGHT_ONLY 具体动作:")
for i, action in enumerate(RIGHT_ONLY):
    print(f"  动作{i}: {action}")

print("\nSIMPLE_MOVEMENT 具体动作:")
for i, action in enumerate(SIMPLE_MOVEMENT):
    print(f"  动作{i}: {action}")

print("\nCOMPLEX_MOVEMENT 具体动作:")
for i, action in enumerate(COMPLEX_MOVEMENT):
    print(f"  动作{i}: {action}")


"""
RIGHT_ONLY 动作数量: 5
SIMPLE_MOVEMENT 动作数量: 7
COMPLEX_MOVEMENT 动作数量: 12

RIGHT_ONLY 具体动作:
  动作0: ['NOOP']
  动作1: ['right']
  动作2: ['right', 'A']
  动作3: ['right', 'B']
  动作4: ['right', 'A', 'B']

SIMPLE_MOVEMENT 具体动作:
  动作0: ['NOOP']
  动作1: ['right']
  动作2: ['right', 'A']
  动作3: ['right', 'B']
  动作4: ['right', 'A', 'B']
  动作5: ['A']
  动作6: ['left']

COMPLEX_MOVEMENT 具体动作:
  动作0: ['NOOP']
  动作1: ['right']
  动作2: ['right', 'A']
  动作3: ['right', 'B']
  动作4: ['right', 'A', 'B']
  动作5: ['A']
  动作6: ['left']
  动作7: ['left', 'A']
  动作8: ['left', 'B']
  动作9: ['left', 'A', 'B']
  动作10: ['down']
  动作11: ['up']
"""