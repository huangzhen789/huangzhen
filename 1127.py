import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# 数据预处理函数
def preprocess_data(file_path):
    """
    从Excel文件中提取结构数据和曲线数据
    """
    df = pd.read_excel(file_path, sheet_name='Sheet1', header=None)
    
    structures = []
    curves = []
    
    print(f"数据总行数: {len(df)}")
    
    # 处理每一组数据（每两行一组）
    for i in range(0, len(df), 2):
        if i + 1 >= len(df):
            break
            
        # 提取结构数据（前25列）
        structure_row = df.iloc[i, :25].values
        
        # 检查是否有空值
        if pd.isna(structure_row).any():
            print(f"跳过第 {i} 行，包含空值")
            continue
            
        structures.append(structure_row)
        
        # 提取曲线数据（应变和应力）
        # 应变：第2n-1行的26-37列（索引25-36）
        # 应力：第2n行的26-37列（索引25-36）
        strain = df.iloc[i, 25:37].values
        stress = df.iloc[i+1, 25:37].values
        
        # 检查曲线数据是否有空值
        if pd.isna(strain).any() or pd.isna(stress).any():
            print(f"跳过第 {i} 行的曲线数据，包含空值")
            structures.pop()  # 移除刚才添加的结构数据
            continue
        
        # 合并为24个特征
        curve_features = np.concatenate([strain, stress])
        curves.append(curve_features)
    
    print(f"成功处理 {len(structures)} 个样本")
    return np.array(structures), np.array(curves)

# 编码材料类型
def encode_materials(structures):
    """
    将材料类型编码为数字标签
    """
    le = LabelEncoder()
    # 将所有材料类型展平后拟合编码器
    all_materials = structures.flatten()
    le.fit(all_materials)
    
    # 对每个结构进行编码
    encoded_structures = np.array([le.transform(structure) for structure in structures])
    
    return encoded_structures, le

# 数据增强函数
def augment_data(structures, curves, n_augment=3):
    """
    通过添加噪声来增强数据
    """
    augmented_structures = []
    augmented_curves = []
    
    for structure, curve in zip(structures, curves):
        # 原始数据
        augmented_structures.append(structure)
        augmented_curves.append(curve)
        
        # 添加噪声创建新样本
        for _ in range(n_augment):
            # 对曲线数据添加噪声
            noise_curve = np.random.normal(0, 0.005, curve.shape)  # 小幅度噪声
            augmented_curve = curve + noise_curve
            
            augmented_curves.append(augmented_curve)
            augmented_structures.append(structure)  # 结构保持不变
    
    return np.array(augmented_structures), np.array(augmented_curves)

# 构建和训练模型
def build_model(X, y, use_neural_network=False):
    """
    构建多输出分类模型
    """
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y[:,0]  # 使用第一列进行分层抽样
    )
    
    if use_neural_network:
        # 使用神经网络
        print("使用神经网络模型...")
        base_classifier = MLPClassifier(
            hidden_layer_sizes=(100, 50),
            activation='relu',
            solver='adam',
            max_iter=1000,
            random_state=42,
            early_stopping=True
        )
    else:
        # 使用随机森林作为基础分类器
        print("使用随机森林模型...")
        base_classifier = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            n_jobs=-1  # 使用所有CPU核心
        )
    
    # 多输出分类器（25个输出）
    model = MultiOutputClassifier(base_classifier)
    model.fit(X_train, y_train)
    
    # 评估模型
    y_pred = model.predict(X_test)
    
    # 计算准确率
    accuracy = accuracy_score(y_test, y_pred)
    print(f"模型准确率: {accuracy:.4f}")
    
    # 计算每个位置的准确率
    position_accuracy = []
    for i in range(25):
        pos_acc = accuracy_score(y_test[:, i], y_pred[:, i])
        position_accuracy.append(pos_acc)
    
    print(f"各位置平均准确率: {np.mean(position_accuracy):.4f}")
    
    return model, X_test, y_test, y_pred, position_accuracy

# 预测新曲线
def predict_structure(model, label_encoder, curve_data):
    """
    使用训练好的模型预测新曲线的结构
    """
    # 确保输入数据形状正确
    if len(curve_data) != 24:
        raise ValueError("输入数据必须包含12个应变值和12个应力值（共24个特征）")
    
    curve_data = curve_data.reshape(1, -1)
    predicted_encoded = model.predict(curve_data)[0]
    predicted_structure = label_encoder.inverse_transform(predicted_encoded)
    
    return predicted_structure.reshape(5, 5)

# 可视化结果
def visualize_results(position_accuracy, label_encoder):
    """
    可视化各位置预测准确率
    """
    plt.figure(figsize=(12, 6))
    
    # 创建5x5网格准确率热图
    accuracy_grid = np.array(position_accuracy).reshape(5, 5)
    
    plt.subplot(1, 2, 1)
    sns.heatmap(accuracy_grid, annot=True, fmt='.3f', cmap='YlOrRd', 
                cbar_kws={'label': '准确率'}, vmin=0, vmax=1)
    plt.title('各位置预测准确率热图')
    plt.xlabel('X位置')
    plt.ylabel('Y位置')
    
    plt.subplot(1, 2, 2)
    positions = range(1, 26)
    plt.bar(positions, position_accuracy, color='skyblue', alpha=0.7)
    plt.axhline(y=np.mean(position_accuracy), color='red', linestyle='--', 
                label=f'平均准确率: {np.mean(position_accuracy):.3f}')
    plt.xlabel('位置编号')
    plt.ylabel('准确率')
    plt.title('各位置预测准确率')
    plt.legend()
    plt.xticks(positions)
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.show()

def visualize_prediction(true_structure, pred_structure, materials):
    """
    可视化真实结构和预测结构
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 创建颜色映射
    unique_materials = np.unique(materials)
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_materials)))
    color_map = dict(zip(unique_materials, colors))
    
    # 真实结构
    true_colors = [[color_map[mat] for mat in row] for row in true_structure]
    ax1.imshow(true_colors)
    ax1.set_title('真实结构')
    ax1.set_xticks(range(5))
    ax1.set_yticks(range(5))
    ax1.grid(True, color='white', linewidth=0.5)
    
    # 添加材料标签
    for i in range(5):
        for j in range(5):
            ax1.text(j, i, true_structure[i, j], ha='center', va='center', 
                    fontweight='bold', fontsize=8)
    
    # 预测结构
    pred_colors = [[color_map[mat] for mat in row] for row in pred_structure]
    ax2.imshow(pred_colors)
    ax2.set_title('预测结构')
    ax2.set_xticks(range(5))
    ax2.set_yticks(range(5))
    ax2.grid(True, color='white', linewidth=0.5)
    
    # 添加材料标签
    for i in range(5):
        for j in range(5):
            ax2.text(j, i, pred_structure[i, j], ha='center', va='center', 
                    fontweight='bold', fontsize=8)
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=color_map[mat], label=mat) 
                      for mat in unique_materials]
    plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()

# 分析特征重要性（仅适用于随机森林）
def analyze_feature_importance(model, feature_names):
    """
    分析特征重要性
    """
    if hasattr(model, 'estimators_'):
        # 计算平均特征重要性
        importances = np.zeros(24)
        for estimator in model.estimators_:
            importances += estimator.feature_importances_
        importances /= len(model.estimators_)
        
        # 可视化特征重要性
        plt.figure(figsize=(10, 6))
        indices = np.argsort(importances)[::-1]
        
        plt.bar(range(24), importances[indices])
        plt.xticks(range(24), [feature_names[i] for i in indices], rotation=45)
        plt.xlabel('特征')
        plt.ylabel('重要性')
        plt.title('特征重要性分析')
        plt.tight_layout()
        plt.show()
        
        return importances
    return None

# 可视化应力-应变曲线
def visualize_stress_strain_curve(strain, stress, title="应力-应变曲线"):
    """
    可视化应力-应变曲线
    """
    plt.figure(figsize=(8, 6))
    plt.plot(strain, stress, 'b-o', linewidth=2, markersize=6)
    plt.xlabel('应变')
    plt.ylabel('应力')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# 主程序
def main():
    # 加载数据
    file_path = "D:/yan_ppt/2025-11-10/SHUJU/sum/multi_701.xlsx"
    
    try:
        print("开始加载数据...")
        structures, curves = preprocess_data(file_path)
        
        if len(structures) == 0:
            print("没有找到有效数据，请检查文件路径和格式")
            return None, None
        
        print(f"成功加载 {len(structures)} 个样本")
        print(f"每个样本的结构形状: {structures[0].shape}")
        print(f"每个样本的曲线特征形状: {curves[0].shape}")
        print(f"结构数据示例: {structures[0]}")
        print(f"曲线数据示例 - 应变: {curves[0][:12]}")
        print(f"曲线数据示例 - 应力: {curves[0][12:]}")
        
        # 编码材料类型
        print("编码材料类型...")
        encoded_structures, label_encoder = encode_materials(structures)
        print("材料类型编码完成")
        print(f"可用的材料类型: {label_encoder.classes_}")
        print(f"材料类型分布: {np.unique(encoded_structures, return_counts=True)}")
        
        # 数据增强（如果样本数量较少）
        if len(structures) < 1000:
            print("进行数据增强...")
            structures_aug, curves_aug = augment_data(encoded_structures, curves, n_augment=2)
            print(f"数据增强后样本数量: {len(structures_aug)}")
        else:
            structures_aug, curves_aug = encoded_structures, curves
        
        # 构建模型
        X = curves_aug  # 特征：24个曲线值
        y = structures_aug  # 目标：25个位置的材料类型
        
        print("开始训练模型...")
        
        # 尝试两种模型
        models = {}
        results = {}
        
        for model_name, use_nn in [("随机森林", False), ("神经网络", True)]:
            print(f"\n训练{model_name}...")
            model, X_test, y_test, y_pred, pos_acc = build_model(X, y, use_neural_network=use_nn)
            models[model_name] = model
            results[model_name] = {
                'model': model,
                'X_test': X_test,
                'y_test': y_test,
                'y_pred': y_pred,
                'position_accuracy': pos_acc
            }
            
            # 可视化结果
            visualize_results(pos_acc, label_encoder)
        
        # 选择最佳模型
        best_model_name = max(results.keys(), 
                             key=lambda x: np.mean(results[x]['position_accuracy']))
        best_model = results[best_model_name]['model']
        best_results = results[best_model_name]
        
        print(f"\n最佳模型: {best_model_name}")
        print(f"最佳模型平均准确率: {np.mean(best_results['position_accuracy']):.4f}")
        
        # 显示预测示例
        print("\n预测示例:")
        for i in range(min(3, len(best_results['X_test']))):
            true_structure_encoded = best_results['y_test'][i]
            pred_structure_encoded = best_results['y_pred'][i]
            
            true_structure = label_encoder.inverse_transform(true_structure_encoded)
            pred_structure = label_encoder.inverse_transform(pred_structure_encoded)
            
            print(f"样本 {i+1}:")
            print("真实结构:")
            print(true_structure.reshape(5, 5))
            print("预测结构:")
            print(pred_structure.reshape(5, 5))
            match_rate = np.mean(true_structure == pred_structure)
            print(f"匹配度: {match_rate:.3f}")
            
            # 可视化对比
            visualize_prediction(true_structure.reshape(5, 5), 
                               pred_structure.reshape(5, 5),
                               label_encoder.classes_)
            print("-" * 50)
        
        # 分析特征重要性（仅适用于随机森林）
        if not best_model_name == "神经网络":
            feature_names = [f'strain_{i+1}' for i in range(12)] + [f'stress_{i+1}' for i in range(12)]
            analyze_feature_importance(best_model, feature_names)
        
        # 保存模型以供后续使用
        model_data = {
            'model': best_model,
            'label_encoder': label_encoder,
            'feature_names': [f'strain_{i+1}' for i in range(12)] + [f'stress_{i+1}' for i in range(12)],
            'model_type': best_model_name,
            'accuracy': np.mean(best_results['position_accuracy'])
        }
        joblib.dump(model_data, 'curve_to_structure_model.pkl')
        print("模型已保存为 'curve_to_structure_model.pkl'")
        
        return best_model, label_encoder, best_results
        
    except Exception as e:
        print(f"处理数据时出错: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

# 使用训练好的模型进行预测
def predict_new_curve(model_path, curve_data):
    """
    使用保存的模型预测新曲线
    """
    try:
        # 加载模型
        model_data = joblib.load(model_path)
        model = model_data['model']
        label_encoder = model_data['label_encoder']
        
        # 预测结构
        predicted_structure = predict_structure(model, label_encoder, curve_data)
        
        print("预测结果:")
        print(predicted_structure)
        
        return predicted_structure
        
    except Exception as e:
        print(f"预测时出错: {e}")
        return None

# 运行主程序
if __name__ == "__main__":
    print("开始训练曲线到结构的预测模型...")
    trained_model, encoder, results = main()
    
    # 定义新曲线数据
    new_strain = [0, 0.22710398, 0.4477145, 0.67194634, 0.89412506, 1.10597862, 
                  1.32596924, 1.53600006, 1.75199996, 1.96800004, 2.18399994, 2.4]
    new_stress = [0, 0.001775313, 0.004253125, 0.007326875, 0.01482375, 0.046956563, 
                  0.135091875, 0.233788125, 0.343190625, 0.46454125, 0.5987975, 0.746322188]
    
    # 合并为24个特征
    new_curve = np.concatenate([new_strain, new_stress])
    
    print("\n" + "="*60)
    print("新曲线预测")
    print("="*60)
    
    # 可视化新曲线
    print("新曲线的应力-应变曲线:")
    visualize_stress_strain_curve(new_strain, new_stress, "新曲线的应力-应变曲线")
    
    print("应变数据:", new_strain)
    print("应力数据:", new_stress)
    
    # 如果有训练好的模型，进行预测
    if trained_model is not None:
        print("\n使用训练好的模型进行预测...")
        predicted_structure = predict_structure(trained_model, encoder, new_curve)
        
        print("\n预测结构:")
        print(predicted_structure)
        
        # 可视化预测结果
        print("\n可视化预测结果:")
        # 创建一个虚拟的真实结构用于对比（这里用预测结构本身）
        visualize_prediction(predicted_structure, predicted_structure, encoder.classes_)
        
    else:
        # 如果模型训练失败，尝试加载已保存的模型
        print("\n尝试加载已保存的模型...")
        try:
            predicted_structure = predict_new_curve('curve_to_structure_model.pkl', new_curve)
            if predicted_structure is not None:
                print("\n可视化预测结果:")
                visualize_prediction(predicted_structure, predicted_structure, 
                                   joblib.load('curve_to_structure_model.pkl')['label_encoder'].classes_)
        except:
            print("无法加载已保存的模型，请确保模型文件存在")
    
    print("\n模型训练和预测完成！")
    print("您可以使用 predict_new_curve() 函数来预测其他新曲线的结构")