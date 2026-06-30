#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler,MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import xgboost 

import sqlalchemy
from sqlalchemy import create_engine
import lightgbm as lgb
from datetime import datetime,timedelta
from joblib import dump
import pickle
from sklearn.preprocessing import StandardScaler,MinMaxScaler



# In[2]:


## add more data
#!pip install lightgbm --config-settings=cmake.define.USE_GPU=ON --proxy=http://172.17.5.199:8080
#!pip install beautifulsoup --proxy=http://172.17.5.199:8080

##取得資料庫資料
engine = create_engine("mysql+mysqlconnector://root:Tdc202106@172.17.11.76:3306/EC")
connection = engine.connect()
HRMFEMP = connection.execute("select * from EC.HRMFEMP")
HRMFEMPE = connection.execute("select * from EC.HRMFEMPE")
HRMUNITV1 = connection.execute("select * from EC.HRMUNITV1")

df_HRMFEMP = pd.DataFrame(HRMFEMP) 
df_HRMFEMPE  = pd.DataFrame(HRMFEMPE) 
df_HRMUNITV1  = pd.DataFrame(HRMUNITV1) 

print (df_HRMFEMP.columns)
print (df_HRMFEMPE.columns)
print (df_HRMUNITV1.columns)


# In[3]:


df_HRMFEMP = pd.DataFrame(df_HRMFEMP,columns=['EMP_NO','EMP_NAME', 'BIRTH_DATE', 'ID_NO', 'SEX_FLAG', 'ENTER_DATE',
       'BEGIN_DATE',  'PROVINCE', 'CITY', 'BIRTH_ZIP',
       'BIRTH_ADDR', 'COM_ZIP','EMP_STATUS'])
df_HRMFEMP


# In[4]:


df_HRMFEMPE = pd.DataFrame(df_HRMFEMPE,columns=['EMP_NO', 'START_DATE', 'SEQ_NO', 'PREVIOUS_SEQ_NO', 'NEXT_SEQ_NO',
       'END_DATE', 'CHANGE_TYPE', 'EMP_TYPE', 'EDUCATION', 'DEPT_ID',
       'STORE_NO', 'TITLE_ID', 'TITLE_DATE', 'FUNC_ID', 'FUNC_DATE',
       'JOBGRADE_ID', 'JOBLEVEL_ID', 'GRADE_DATE', 'CHANGE_NO', 'UPD_TIME'])
df_HRMFEMPE


# In[5]:


print (df_HRMUNITV1.columns)
df_HRMUNITV1 = pd.DataFrame(df_HRMUNITV1,columns=['UNIT_TYPE', 'UNIT_ID', 'PARENT_UNIT_ID',
       'LEVEL3_UNIT_ID',
       'LEVEL2_UNIT_ID', 'LEVEL1_UNIT_ID', 'DEPT_LEVEL', 'EXIST_FLAG', 'IS_DC_CENTER',
       'LEVEL2_IS_DC_CENTER', 'ACTUAL_PARENT_UNIT_ID','SLRY_UNIT_ID'])

df_HRMUNITV1


# In[6]:


result = pd.merge(df_HRMFEMP, df_HRMFEMPE, left_on=['EMP_NO'], right_on=['EMP_NO'], how='right')

result = result[(result['EMP_NO'] != 102050029) & (result['EMP_NO'] != 108040321)]

result


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[7]:


result_2 = pd.merge(result, df_HRMUNITV1, left_on=['DEPT_ID'], right_on=['UNIT_ID'], how='left')
#result_2.to_csv('HR_history.csv',encoding='utf8')


# In[8]:


print (result_2.columns)
result_2


# In[9]:


result_2 = pd.get_dummies(result_2,columns=['UNIT_ID', 'PARENT_UNIT_ID', 'LEVEL3_UNIT_ID',
                                            'LEVEL2_UNIT_ID', 'LEVEL1_UNIT_ID'])
result_2


# In[10]:


print (result_2.columns.to_list())


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[11]:


#result_2 = pd.get_dummies(result_2,columns=['DEPT_ID','JOBGRADE_ID', 'JOBLEVEL_ID',])
#result_2

## AGE
# 将生日列转换为日期类型
result_2['BIRTH_DATE'] = pd.to_datetime(result_2['BIRTH_DATE']) 
# 获取今天的日期
today = pd.Timestamp(datetime.now().date())
# 计算年龄
result_2['age'] = (today - result_2['BIRTH_DATE']).astype('<m8[Y]')

result_2


# In[12]:


result_2['START_DATE'] = pd.to_datetime(result_2['START_DATE'])
result_2['ENTER_DATE'] = pd.to_datetime(result_2['ENTER_DATE'])
result_2['interval'] = (result_2['START_DATE']-result_2['ENTER_DATE']).dt.days
result_2['interval_year'] = result_2['interval'] / 365 
##change to year 
result_2_group = result_2.groupby(['EMP_NO','EMP_NAME'])['interval_year'].max().reset_index()


# In[13]:


result_2_group['interval_year'] = round(result_2_group['interval_year'])

result_2_group.to_csv('HR_yearinterval.csv',encoding='utf8')
result_2_group
## 總年資


# In[14]:


## merge all data 
df_attrition_ped = pd.merge(result_2, result_2_group, left_on=['EMP_NO','EMP_NAME'], right_on=['EMP_NO','EMP_NAME'], how='left')

#df_attrition_ped.to_csv('df_attrition_ped.csv',encoding='utf8')
#print (df_attrition_ped.dtypes)
df_attrition_ped


# In[15]:


df_attrition_ped['CHANGE_TYPE'] = df_attrition_ped['CHANGE_TYPE'].astype(int)
df_attrition_ped['promotion'] = df_attrition_ped['CHANGE_TYPE'] == 10
df_promotion = df_attrition_ped.groupby(['EMP_NO','EMP_NAME'])['promotion'].any().reset_index()
df_promotion_count = df_attrition_ped.groupby(['EMP_NO','EMP_NAME'])['promotion'].sum().reset_index() ## 被升遷次數

df_promotion_count
df_promotion = pd.merge(df_promotion,df_promotion_count,on=['EMP_NO','EMP_NAME'])
df_promotion = df_promotion.rename(columns={'promotion_x':'promotion','promotion_y':'promotion_total'})
df_promotion
## 是有曾有過晉升


# In[16]:


## merge all data 
df_attrition_ped_2 = pd.merge(df_attrition_ped, df_promotion, left_on=['EMP_NO','EMP_NAME'], right_on=['EMP_NO','EMP_NAME'], how='left')

#df_attrition_ped.to_csv('df_attrition_ped.csv',encoding='utf8')
print (df_attrition_ped_2.columns)
df_attrition_ped_2


# In[17]:


'''
df_attrition_ped_2 = pd.DataFrame(df_attrition_ped_2,columns=['EMP_NO', 'EMP_NAME', 'SEX_FLAG',
       'BIRTH_ZIP', 'SEQ_NO', 'PREVIOUS_SEQ_NO', 'NEXT_SEQ_NO', 'EMP_TYPE', 'EDUCATION', 'DEPT_ID',
       'TITLE_ID', 'FUNC_ID','JOBGRADE_ID', 'JOBLEVEL_ID', 'CHANGE_NO',
       'UNIT_TYPE', 'UNIT_ID', 'PARENT_UNIT_ID', 'LEVEL3_UNIT_ID',
       'LEVEL2_UNIT_ID', 'LEVEL1_UNIT_ID', 'DEPT_LEVEL', 'EXIST_FLAG',
       'IS_DC_CENTER', 'LEVEL2_IS_DC_CENTER', 'age', 'interval_year_y',
       'promotion_y','EMP_STATUS'])
'''


# In[18]:


#df_attrition_ped.to_csv('df_attrition_ped_2.csv',encoding='utf8')

df_attrition_ped_2


# In[19]:


print(df_attrition_ped_2.columns)


# In[20]:


from datetime import datetime
df_attrition_ped_2['ENTER_DATE'] = pd.to_datetime(df_attrition_ped_2['ENTER_DATE'], format='%Y-%m-%d')

# 打印一些信息來確認轉換是否成功
print("END_DATE 列的數據類型:", df_attrition_ped_2['ENTER_DATE'].dtype)


# In[21]:


df_attrition_ped_2['ENTER_DATE'] = pd.to_datetime(df_attrition_ped_2['ENTER_DATE'])

df_attrition_ped_2['EMP_STATUS'] = df_attrition_ped_2['EMP_STATUS'].fillna(0).astype(int)

'''
condition = (
    (df_attrition_ped_2['ENTER_DATE'] < 2009-01-01) & 
    (df_attrition_ped_2['EMP_STATUS'].fillna(4).astype(float) == 4)
)


# 使用 mask 方法
df_attrition_ped_2_2001 = df_attrition_ped_2.mask(condition).dropna(subset=['ENTER_DATE', 'EMP_STATUS'])

'''

df_attrition_ped_2_2001 = df_attrition_ped_2

# 重置索引
df_attrition_ped_2_2001 = df_attrition_ped_2_2001.reset_index(drop=True)

#df_attrition_ped_2_2001.to_csv('df_attrition_ped_2_2001.csv',encoding='utf8')
df_attrition_ped_2_2001


# In[22]:


print(df_attrition_ped_2_2001.columns)


# In[23]:


'''
# 創建新列根據條件邏輯
df_attrition_ped_2['3year_promotion'] = (df_attrition_ped_2['interval_year_x'] < 3) & df_attrition_ped_2['promotion_x']
df_attrition_ped_2['3_5year_promotion'] = (df_attrition_ped_2['interval_year_x'] > 3) & (df_attrition_ped_2['interval_year_x'] <= 5) & df_attrition_ped_2['promotion_x']
df_attrition_ped_2['5up_year_promotion'] = (df_attrition_ped_2['interval_year_x'] > 5) & df_attrition_ped_2['promotion_x']

# 將布林值轉為 'TRUE' 和 'FALSE'
df_attrition_ped_2['3year_promotion'] = df_attrition_ped_2['3year_promotion'].apply(lambda x: 'TRUE' if x else 'FALSE')
df_attrition_ped_2['3_5year_promotion'] = df_attrition_ped_2['3_5year_promotion'].apply(lambda x: 'TRUE' if x else 'FALSE')
df_attrition_ped_2['5up_year_promotion'] = df_attrition_ped_2['5up_year_promotion'].apply(lambda x: 'TRUE' if x else 'FALSE')



# 保存到CSV文件
df_attrition_ped_2.to_csv('df_attrition_ped_20240801.csv', encoding='utf-8')

# 顯示結果
print(df_attrition_ped_2)
'''


# In[24]:


import pandas as pd

# 確保數據按人員ID和日期排序
df_attrition_ped_2_2001 = df_attrition_ped_2_2001.sort_values(['EMP_NO', 'START_DATE'])

# 初始化新列
df_attrition_ped_2_2001['3year_promotion'] = 'FALSE'
df_attrition_ped_2_2001['3_5year_promotion'] = 'FALSE'
df_attrition_ped_2_2001['5up_year_promotion'] = 'FALSE'

# 創建一個函數來計算晉升間隔並分類
def classify_promotion(group):
    # 只考慮晉升的情況
    promotions = group[group['promotion_x'] == True]
    
    if len(promotions) == 0:
        return pd.Series({'3year_promotion': 'FALSE', '3_5year_promotion': 'FALSE', '5up_year_promotion': 'FALSE'})
    elif len(promotions) == 1:
        # 對於只晉升一次的情況，計算從入職到晉升的時間
        first_promotion = promotions.iloc[0]
        interval = (first_promotion['START_DATE'] - group['ENTER_DATE'].iloc[0]).days / 365.25
        
        if 0 < interval < 3:
            return pd.Series({'3year_promotion': 'TRUE', '3_5year_promotion': 'FALSE', '5up_year_promotion': 'FALSE'})
        elif 3 <= interval <= 5:
            return pd.Series({'3year_promotion': 'FALSE', '3_5year_promotion': 'TRUE', '5up_year_promotion': 'FALSE'})
        elif interval > 5:
            return pd.Series({'3year_promotion': 'FALSE', '3_5year_promotion': 'FALSE', '5up_year_promotion': 'TRUE'})
    else:
        # 對於多次晉升的情況，使用原來的邏輯
        intervals = promotions['interval_year_x'].diff()
        
        three_year = any((intervals > 0) & (intervals < 3))
        three_to_five = any((intervals >= 3) & (intervals <= 5))
        five_up = any(intervals > 5)
        
        return pd.Series({
            '3year_promotion': 'TRUE' if three_year else 'FALSE',
            '3_5year_promotion': 'TRUE' if three_to_five else 'FALSE',
            '5up_year_promotion': 'TRUE' if five_up else 'FALSE'
        })

# 應用函數到每個員工組
result = df_attrition_ped_2_2001.groupby('EMP_NO').apply(classify_promotion)

# 將結果合併回原始 DataFrame
df_attrition_ped_2_2001 = df_attrition_ped_2_2001.merge(result, left_on='EMP_NO', right_index=True, how='left', suffixes=('', '_new'))

# 更新原有的列
for col in ['3year_promotion', '3_5year_promotion', '5up_year_promotion']:
    df_attrition_ped_2_2001[col] = df_attrition_ped_2_2001[col + '_new'].fillna(df_attrition_ped_2_2001[col])
    df_attrition_ped_2_2001.drop(columns=[col + '_new'], inplace=True)

# 保存到CSV文件
#df_attrition_ped_2_2001.to_csv('df_attrition_ped_2_2001.csv', encoding='utf-8')

# 顯示結果
print(df_attrition_ped_2_2001)


# In[25]:


import pandas as pd

# 假設 df_attrition_ped_2_2001 已經存在

# 首先，我們需要確保數據按人員ID和日期排序
df_attrition_ped_2_2001 = df_attrition_ped_2_2001.sort_values(['EMP_NO', 'START_DATE'])

# 初始化新列
df_attrition_ped_2_2001['3year_promotion'] = 'FALSE'
df_attrition_ped_2_2001['3_5year_promotion'] = 'FALSE'
df_attrition_ped_2_2001['5up_year_promotion'] = 'FALSE'


# 創建一個函數來計算晉升間隔並分類
def classify_promotion(group):
    # 只考慮晉升的情況
    promotions = group[group['promotion_x'] == True]
    
    if len(promotions) < 2:
        return pd.Series({'3year_promotion': 'FALSE', '3_5year_promotion': 'FALSE', '5up_year_promotion': 'FALSE'})
    
    # 計算相鄰晉升之間的間隔
    intervals = promotions['interval_year_x'].diff()
    
    # 分類
    three_year = any((intervals > 0) & (intervals < 3))
    three_to_five = any((intervals >= 3) & (intervals <= 5))
    five_up = any(intervals > 5)
    
    return pd.Series({
        '3year_promotion': 'TRUE' if three_year else 'FALSE',
        '3_5year_promotion': 'TRUE' if three_to_five else 'FALSE',
        '5up_year_promotion': 'TRUE' if five_up else 'FALSE'
    })

# 應用函數到每個員工組
result = df_attrition_ped_2_2001.groupby('EMP_NO').apply(classify_promotion)

# 將結果合併回原始 DataFrame
df_attrition_ped_2_2001 = df_attrition_ped_2_2001.merge(result, left_on='EMP_NO', right_index=True, how='left',suffixes=('', '_new'))



# 保存到CSV文件
#df_attrition_ped_2_2001.to_csv('df_attrition_ped_2_2001.csv', encoding='utf-8')

# 顯示結果
df_attrition_ped_2_2001


# In[26]:


print(df_attrition_ped_2_2001.columns.tolist())


# In[27]:


df_attrition_ped_2_2001 = df_attrition_ped_2_2001.reset_index(drop=True)

# 然後，創建新的 DataFrame，同時確保我們只選擇存在的列
columns_to_select = [
   'EMP_NO', 'EMP_NAME', 'BIRTH_DATE', 'ID_NO', 'SEX_FLAG', 'ENTER_DATE', 'BEGIN_DATE', 'PROVINCE', 'CITY', 'BIRTH_ZIP', 
    'BIRTH_ADDR', 'COM_ZIP', 'EMP_STATUS', 'START_DATE', 'SEQ_NO', 'PREVIOUS_SEQ_NO', 'NEXT_SEQ_NO', 'END_DATE',
    'CHANGE_TYPE', 'EMP_TYPE', 'EDUCATION', 'DEPT_ID', 'STORE_NO', 'TITLE_ID', 'TITLE_DATE', 'FUNC_ID', 'FUNC_DATE', 
    'JOBGRADE_ID', 'JOBLEVEL_ID', 'GRADE_DATE', 'CHANGE_NO', 'UPD_TIME', 'UNIT_TYPE', 'DEPT_LEVEL', 'EXIST_FLAG', 
    'IS_DC_CENTER', 'LEVEL2_IS_DC_CENTER', 'ACTUAL_PARENT_UNIT_ID', 'SLRY_UNIT_ID', 'age', 'interval', 
    'interval_year_x', 'UNIT_ID_A000', 'UNIT_ID_A001', 'UNIT_ID_A0B0', 'UNIT_ID_A0C0', 'UNIT_ID_A0M0', 
    'UNIT_ID_A0T0', 'UNIT_ID_AA30', 'UNIT_ID_AA31', 'UNIT_ID_AA32', 'UNIT_ID_B0P0', 'UNIT_ID_C000', 
    'UNIT_ID_C001', 'UNIT_ID_C002', 'UNIT_ID_C003', 'UNIT_ID_C004', 'UNIT_ID_D000', 'UNIT_ID_D0D1', 
    'UNIT_ID_D0D2', 'UNIT_ID_D0G0', 'UNIT_ID_D0J0', 'UNIT_ID_DBP0', 'UNIT_ID_DCD0', 'UNIT_ID_DCP0', 
    'UNIT_ID_DFD0', 'UNIT_ID_DFP0', 'UNIT_ID_DHD0', 'UNIT_ID_DHG0', 'UNIT_ID_DHP0', 'UNIT_ID_DKD0', 
    'UNIT_ID_DKP0', 'UNIT_ID_DKP1', 'UNIT_ID_E000', 'UNIT_ID_E0G0', 'UNIT_ID_E0H0', 'UNIT_ID_E0I0', 
    'UNIT_ID_E0J0', 'UNIT_ID_E0P0', 'UNIT_ID_E0Q0', 'UNIT_ID_E0R0', 'UNIT_ID_F000', 'UNIT_ID_F0A0', 
    'UNIT_ID_F0F0', 'UNIT_ID_F0T0', 'UNIT_ID_G000', 'UNIT_ID_G100', 'UNIT_ID_G101', 'UNIT_ID_G102',
    'UNIT_ID_G103', 'UNIT_ID_G104', 'UNIT_ID_G105', 'UNIT_ID_G106', 'UNIT_ID_G200', 'UNIT_ID_G201', 
    'UNIT_ID_G202', 'UNIT_ID_G203', 'UNIT_ID_GA01', 'UNIT_ID_GA02', 'UNIT_ID_GA03', 'UNIT_ID_GB00', 
    'UNIT_ID_GB01', 'UNIT_ID_GC00', 'UNIT_ID_GC01', 'UNIT_ID_GC02', 'UNIT_ID_GC03', 'UNIT_ID_GD00',
    'UNIT_ID_GD01', 'UNIT_ID_GD02', 'UNIT_ID_GE01', 'UNIT_ID_GE02', 'UNIT_ID_GE03', 'UNIT_ID_GF00', 
    'UNIT_ID_GF01', 'UNIT_ID_GF02', 'UNIT_ID_GG00', 'UNIT_ID_GG01', 'UNIT_ID_GH00', 'UNIT_ID_GH01', 
    'UNIT_ID_GH02', 'UNIT_ID_GI00', 'UNIT_ID_GI01', 'UNIT_ID_GI02', 'UNIT_ID_GI03', 'UNIT_ID_GI04', 
    'UNIT_ID_H000', 'UNIT_ID_H0G0', 'UNIT_ID_H0J0', 'UNIT_ID_HCD0', 'UNIT_ID_HCP0', 'UNIT_ID_I000', 
    'UNIT_ID_I0E0', 'UNIT_ID_I0P0', 'UNIT_ID_I0S0', 'UNIT_ID_I100', 'UNIT_ID_I101', 'UNIT_ID_I102', 
    'UNIT_ID_I103', 'UNIT_ID_I104', 'UNIT_ID_I105', 'UNIT_ID_I106', 'UNIT_ID_I200', 'UNIT_ID_I201', 
    'UNIT_ID_I202', 'UNIT_ID_I301', 'UNIT_ID_I302', 'UNIT_ID_J000', 'UNIT_ID_J0J0', 'UNIT_ID_J100', 
    'UNIT_ID_J101', 'UNIT_ID_J102', 'UNIT_ID_J103', 'UNIT_ID_J104', 'UNIT_ID_K000', 'UNIT_ID_K0G0', 
    'UNIT_ID_K0J0', 'UNIT_ID_KCD1', 'UNIT_ID_KCD2', 'UNIT_ID_KCD3', 'UNIT_ID_KCP1', 'UNIT_ID_KKD0', 
    'UNIT_ID_KKP0', 'UNIT_ID_L000', 'UNIT_ID_L0D1', 'UNIT_ID_L0D2', 'UNIT_ID_L0D3', 'UNIT_ID_L0G0', 
    'UNIT_ID_L0J0', 'UNIT_ID_L0P0', 'UNIT_ID_L0P3', 'UNIT_ID_LCD0', 'UNIT_ID_LCP0', 'UNIT_ID_LFD0', 
    'UNIT_ID_LFP0', 'UNIT_ID_LKD0', 'UNIT_ID_LKP0', 'UNIT_ID_LWD1', 'UNIT_ID_M000', 'UNIT_ID_M0A0', 
    'UNIT_ID_M0F0', 'UNIT_ID_M0H0', 'UNIT_ID_N000', 'UNIT_ID_O000', 'UNIT_ID_O0F0', 'UNIT_ID_O0M0', 
    'UNIT_ID_P000', 'UNIT_ID_P0P0', 'UNIT_ID_P0T0', 'UNIT_ID_P101', 'UNIT_ID_P102', 'UNIT_ID_P200', 
    'UNIT_ID_P201', 'UNIT_ID_P202', 'UNIT_ID_P203', 'UNIT_ID_Q000', 'UNIT_ID_QA00', 'UNIT_ID_QA01', 
    'UNIT_ID_QA02', 'UNIT_ID_QA03', 'UNIT_ID_QB00', 'UNIT_ID_QB01', 'UNIT_ID_QB02', 'UNIT_ID_QC00', 
    'UNIT_ID_QC01', 'UNIT_ID_QC02', 'UNIT_ID_QC03', 'UNIT_ID_QD01', 'UNIT_ID_QD02', 'UNIT_ID_QD03', 
    'UNIT_ID_QD04', 'UNIT_ID_QD05', 'UNIT_ID_QD06', 'UNIT_ID_QD07', 'UNIT_ID_QD08', 'UNIT_ID_QE00', 
    'UNIT_ID_QE01', 'UNIT_ID_QE02', 'UNIT_ID_QE03', 'UNIT_ID_QE04', 'UNIT_ID_QE05', 'UNIT_ID_QE06', 
    'UNIT_ID_QE07', 'UNIT_ID_QE08', 'UNIT_ID_QE09', 'UNIT_ID_QF00', 'UNIT_ID_QF01', 'UNIT_ID_QF02', 
    'UNIT_ID_QF03', 'UNIT_ID_QF04', 'UNIT_ID_QF06', 'UNIT_ID_QF07', 'UNIT_ID_QK01', 'UNIT_ID_QK02', 
    'UNIT_ID_QK03', 'UNIT_ID_QK04', 'UNIT_ID_QK05', 'UNIT_ID_QK06', 'UNIT_ID_QK07', 'UNIT_ID_QL01', 
    'UNIT_ID_QL02', 'UNIT_ID_QL04', 'UNIT_ID_QL05', 'UNIT_ID_QL06', 'UNIT_ID_QL07', 'UNIT_ID_QT01', 
    'UNIT_ID_QT02', 'UNIT_ID_QT03', 'UNIT_ID_QT04', 'UNIT_ID_QU01', 'UNIT_ID_QU02', 'UNIT_ID_QU03', 
    'UNIT_ID_QU04', 'UNIT_ID_QU05', 'UNIT_ID_QU06', 'UNIT_ID_QU07', 'UNIT_ID_QU08', 'UNIT_ID_QY01', 
    'UNIT_ID_QY02', 'UNIT_ID_QY03', 'UNIT_ID_QY04', 'UNIT_ID_R000', 'UNIT_ID_RF00', 'UNIT_ID_RF01', 
    'UNIT_ID_S000', 'UNIT_ID_SA00', 'UNIT_ID_SA01', 'UNIT_ID_SB00', 'UNIT_ID_SB01', 'UNIT_ID_SC00', 
    'UNIT_ID_SC01', 'UNIT_ID_SC02', 'UNIT_ID_T000', 'UNIT_ID_T0G0', 'UNIT_ID_T0J0', 'UNIT_ID_TCD1', 
    'UNIT_ID_TCD2', 'UNIT_ID_TCD3', 'UNIT_ID_TCP1', 'UNIT_ID_TKD0', 'UNIT_ID_TKP0', 'UNIT_ID_U000', 
    'UNIT_ID_U0D0', 'UNIT_ID_U0G0', 'UNIT_ID_U0J0', 'UNIT_ID_UCD0', 'UNIT_ID_UCP0', 'UNIT_ID_UCP1', 
    'UNIT_ID_UCP2', 'UNIT_ID_UCP3', 'UNIT_ID_UCP4', 'UNIT_ID_UCP5', 'UNIT_ID_UCP6', 'UNIT_ID_UCP7', 
    'UNIT_ID_UCP8', 'UNIT_ID_V000', 'UNIT_ID_V100', 'UNIT_ID_V101', 'UNIT_ID_V102', 'UNIT_ID_V103', 
    'UNIT_ID_V104', 'UNIT_ID_V105', 'UNIT_ID_V106', 'UNIT_ID_V200', 'UNIT_ID_V201', 'UNIT_ID_V300', 
    'UNIT_ID_V301', 'UNIT_ID_V401', 'UNIT_ID_V402', 'UNIT_ID_V403', 'UNIT_ID_V404', 'UNIT_ID_V500', 
    'UNIT_ID_V501', 'UNIT_ID_V502', 'UNIT_ID_W000', 'UNIT_ID_W100', 'UNIT_ID_W101', 'UNIT_ID_W102', 
    'UNIT_ID_W200', 'UNIT_ID_W201', 'UNIT_ID_W202', 'UNIT_ID_WA00', 'UNIT_ID_WA01', 'UNIT_ID_WA02', 
    'UNIT_ID_WA03', 'UNIT_ID_WA04', 'UNIT_ID_WB00', 'UNIT_ID_WB01', 'UNIT_ID_WC00', 'UNIT_ID_WC01', 
    'UNIT_ID_WC02', 'UNIT_ID_WD00', 'UNIT_ID_WD01', 'UNIT_ID_WD02', 'UNIT_ID_WE00', 'UNIT_ID_WE01', 
    'UNIT_ID_WF00', 'UNIT_ID_WF01', 'UNIT_ID_WF02', 'UNIT_ID_WF03', 'UNIT_ID_WF04', 'UNIT_ID_WG00', 
    'UNIT_ID_WG01', 'UNIT_ID_WG02', 'UNIT_ID_WH00', 'UNIT_ID_WH01', 'UNIT_ID_WH02', 'UNIT_ID_WH03', 
    'UNIT_ID_X000', 'UNIT_ID_X001', 'UNIT_ID_X0F0', 'UNIT_ID_Y000', 'UNIT_ID_Y0D0', 'UNIT_ID_Y0G0', 
    'UNIT_ID_Y0J0', 'UNIT_ID_YCD0', 'UNIT_ID_YCP0', 'UNIT_ID_YCP1', 'UNIT_ID_YKD0', 'UNIT_ID_YKP0', 
    'UNIT_ID_Z000', 'UNIT_ID_ZA01', 'UNIT_ID_ZA02', 'UNIT_ID_ZA03', 'UNIT_ID_ZA04', 'UNIT_ID_ZD01', 
    'UNIT_ID_ZD02', 'UNIT_ID_ZE00', 'UNIT_ID_ZE01', 'UNIT_ID_ZF00', 'UNIT_ID_ZF01', 'UNIT_ID_ZH01', 
    'UNIT_ID_ZH02', 'UNIT_ID_ZI01', 'UNIT_ID_ZI02', 'UNIT_ID_ZK00', 'UNIT_ID_ZK01', 'UNIT_ID_ZK02', 
    'UNIT_ID_ZK03', 'UNIT_ID_ZK04', 'UNIT_ID_ZK05', 'UNIT_ID_ZL01', 'UNIT_ID_ZL02', 'UNIT_ID_ZL03', 
    'UNIT_ID_ZL04', 'UNIT_ID_ZL05', 'UNIT_ID_ZL06', 'UNIT_ID_ZL07', 'UNIT_ID_ZL08', 'UNIT_ID_ZL09', 
    'UNIT_ID_ZL10', 'UNIT_ID_ZL11', 'UNIT_ID_ZL12', 'UNIT_ID_ZL13', 'UNIT_ID_ZL14', 'UNIT_ID_ZL15', 
    'UNIT_ID_ZL16', 'UNIT_ID_ZL17', 'UNIT_ID_ZL18', 'UNIT_ID_ZL19', 'UNIT_ID_ZL22', 'UNIT_ID_ZL23', 
    'UNIT_ID_ZL24', 'UNIT_ID_ZL25', 'UNIT_ID_ZL26', 'UNIT_ID_ZL28', 'UNIT_ID_ZMF0', 'UNIT_ID_ZN00', 
    'UNIT_ID_ZN01', 'UNIT_ID_ZP00', 'UNIT_ID_ZP01', 'UNIT_ID_ZP02', 'UNIT_ID_ZP03', 'UNIT_ID_ZP05', 
    'UNIT_ID_ZQ00', 'UNIT_ID_ZQ01', 'UNIT_ID_ZQ02', 'UNIT_ID_ZQ03', 'UNIT_ID_ZQ04', 'UNIT_ID_ZQ05', 
    'UNIT_ID_ZQ06', 'UNIT_ID_ZQ07', 'UNIT_ID_ZS00', 'UNIT_ID_ZS01', 'UNIT_ID_ZS03', 'UNIT_ID_ZS04', 
    'UNIT_ID_ZT00', 'UNIT_ID_ZT01', 'UNIT_ID_ZT02', 'UNIT_ID_ZT03', 'UNIT_ID_ZT04', 'UNIT_ID_ZT05', 
    'PARENT_UNIT_ID_A000', 'PARENT_UNIT_ID_AA30', 'PARENT_UNIT_ID_B000', 'PARENT_UNIT_ID_C000', 
    'PARENT_UNIT_ID_D000', 'PARENT_UNIT_ID_E000', 'PARENT_UNIT_ID_F000', 'PARENT_UNIT_ID_G000', 
    'PARENT_UNIT_ID_G100', 'PARENT_UNIT_ID_G200', 'PARENT_UNIT_ID_GB00', 'PARENT_UNIT_ID_GC00', 
    'PARENT_UNIT_ID_GD00', 'PARENT_UNIT_ID_GE00', 'PARENT_UNIT_ID_GF00', 'PARENT_UNIT_ID_GG00', 
    'PARENT_UNIT_ID_GH00', 'PARENT_UNIT_ID_GI00', 'PARENT_UNIT_ID_H000', 'PARENT_UNIT_ID_I000', 
    'PARENT_UNIT_ID_I100', 'PARENT_UNIT_ID_I200', 'PARENT_UNIT_ID_I300', 'PARENT_UNIT_ID_J000', 
    'PARENT_UNIT_ID_J100', 'PARENT_UNIT_ID_K000', 'PARENT_UNIT_ID_L000', 'PARENT_UNIT_ID_M000', 
    'PARENT_UNIT_ID_N000', 'PARENT_UNIT_ID_O000', 'PARENT_UNIT_ID_P000', 'PARENT_UNIT_ID_P200', 
    'PARENT_UNIT_ID_Q000', 'PARENT_UNIT_ID_QA00', 'PARENT_UNIT_ID_QB00', 'PARENT_UNIT_ID_QC00', 
    'PARENT_UNIT_ID_QE00', 'PARENT_UNIT_ID_QF00', 'PARENT_UNIT_ID_R000', 'PARENT_UNIT_ID_RF00', 
    'PARENT_UNIT_ID_S000', 'PARENT_UNIT_ID_SA00', 'PARENT_UNIT_ID_SB00', 'PARENT_UNIT_ID_SC00', 
    'PARENT_UNIT_ID_T000', 'PARENT_UNIT_ID_U000', 'PARENT_UNIT_ID_V000', 'PARENT_UNIT_ID_V100', 
    'PARENT_UNIT_ID_V200', 'PARENT_UNIT_ID_V300', 'PARENT_UNIT_ID_V400', 'PARENT_UNIT_ID_V500', 
    'PARENT_UNIT_ID_W000', 'PARENT_UNIT_ID_W100', 'PARENT_UNIT_ID_W200', 'PARENT_UNIT_ID_WA00', 
    'PARENT_UNIT_ID_WB00', 'PARENT_UNIT_ID_WC00', 'PARENT_UNIT_ID_WD00', 'PARENT_UNIT_ID_WE00', 
    'PARENT_UNIT_ID_WF00', 'PARENT_UNIT_ID_WG00', 'PARENT_UNIT_ID_WH00', 'PARENT_UNIT_ID_X000', 
    'PARENT_UNIT_ID_Y000', 'PARENT_UNIT_ID_Z000', 'PARENT_UNIT_ID_ZA00', 'PARENT_UNIT_ID_ZE00', 
    'PARENT_UNIT_ID_ZK00', 'PARENT_UNIT_ID_ZN00', 'PARENT_UNIT_ID_ZP00', 'PARENT_UNIT_ID_ZQ00', 
    'PARENT_UNIT_ID_ZS00', 'PARENT_UNIT_ID_ZT00', 'LEVEL3_UNIT_ID_A000', 'LEVEL3_UNIT_ID_A001', 
    'LEVEL3_UNIT_ID_A0B0', 'LEVEL3_UNIT_ID_A0C0', 'LEVEL3_UNIT_ID_A0M0', 'LEVEL3_UNIT_ID_A0T0', 
    'LEVEL3_UNIT_ID_AA30', 'LEVEL3_UNIT_ID_AA31', 'LEVEL3_UNIT_ID_AA32', 'LEVEL3_UNIT_ID_B0P0', 
    'LEVEL3_UNIT_ID_C000', 'LEVEL3_UNIT_ID_C001', 'LEVEL3_UNIT_ID_C002', 'LEVEL3_UNIT_ID_C003', 
    'LEVEL3_UNIT_ID_C004', 'LEVEL3_UNIT_ID_D000', 'LEVEL3_UNIT_ID_D0D1', 'LEVEL3_UNIT_ID_D0D2', 
    'LEVEL3_UNIT_ID_D0G0', 'LEVEL3_UNIT_ID_D0J0', 'LEVEL3_UNIT_ID_DBP0', 'LEVEL3_UNIT_ID_DCD0', 
    'LEVEL3_UNIT_ID_DCP0', 'LEVEL3_UNIT_ID_DFD0', 'LEVEL3_UNIT_ID_DFP0', 'LEVEL3_UNIT_ID_DHD0', 
    'LEVEL3_UNIT_ID_DHG0', 'LEVEL3_UNIT_ID_DHP0', 'LEVEL3_UNIT_ID_DKD0', 'LEVEL3_UNIT_ID_DKP0', 
    'LEVEL3_UNIT_ID_DKP1', 'LEVEL3_UNIT_ID_E000', 'LEVEL3_UNIT_ID_E0G0', 'LEVEL3_UNIT_ID_E0H0', 
    'LEVEL3_UNIT_ID_E0I0', 'LEVEL3_UNIT_ID_E0J0', 'LEVEL3_UNIT_ID_E0P0', 'LEVEL3_UNIT_ID_E0Q0', 
    'LEVEL3_UNIT_ID_E0R0', 'LEVEL3_UNIT_ID_F000', 'LEVEL3_UNIT_ID_F0A0', 'LEVEL3_UNIT_ID_F0F0', 
    'LEVEL3_UNIT_ID_F0T0', 'LEVEL3_UNIT_ID_G000', 'LEVEL3_UNIT_ID_G100', 'LEVEL3_UNIT_ID_G101', 
    'LEVEL3_UNIT_ID_G102', 'LEVEL3_UNIT_ID_G103', 'LEVEL3_UNIT_ID_G104', 'LEVEL3_UNIT_ID_G105', 
    'LEVEL3_UNIT_ID_G106', 'LEVEL3_UNIT_ID_G200', 'LEVEL3_UNIT_ID_G201', 'LEVEL3_UNIT_ID_G202', 
    'LEVEL3_UNIT_ID_G203', 'LEVEL3_UNIT_ID_GA01', 'LEVEL3_UNIT_ID_GA02', 'LEVEL3_UNIT_ID_GA03', 
    'LEVEL3_UNIT_ID_GB00', 'LEVEL3_UNIT_ID_GB01', 'LEVEL3_UNIT_ID_GC00', 'LEVEL3_UNIT_ID_GC01', 
    'LEVEL3_UNIT_ID_GC02', 'LEVEL3_UNIT_ID_GC03', 'LEVEL3_UNIT_ID_GD00', 'LEVEL3_UNIT_ID_GD01', 
    'LEVEL3_UNIT_ID_GD02', 'LEVEL3_UNIT_ID_GE01', 'LEVEL3_UNIT_ID_GE02', 'LEVEL3_UNIT_ID_GE03', 
    'LEVEL3_UNIT_ID_GF00', 'LEVEL3_UNIT_ID_GF01', 'LEVEL3_UNIT_ID_GF02', 'LEVEL3_UNIT_ID_GG00', 
    'LEVEL3_UNIT_ID_GG01', 'LEVEL3_UNIT_ID_GH00', 'LEVEL3_UNIT_ID_GH01', 'LEVEL3_UNIT_ID_GH02', 
    'LEVEL3_UNIT_ID_GI00', 'LEVEL3_UNIT_ID_GI01', 'LEVEL3_UNIT_ID_GI02', 'LEVEL3_UNIT_ID_GI03', 
    'LEVEL3_UNIT_ID_GI04', 'LEVEL3_UNIT_ID_H000', 'LEVEL3_UNIT_ID_H0G0', 'LEVEL3_UNIT_ID_H0J0', 
    'LEVEL3_UNIT_ID_HCD0', 'LEVEL3_UNIT_ID_HCP0', 'LEVEL3_UNIT_ID_I000', 'LEVEL3_UNIT_ID_I0E0', 
    'LEVEL3_UNIT_ID_I0P0', 'LEVEL3_UNIT_ID_I0S0', 'LEVEL3_UNIT_ID_I100', 'LEVEL3_UNIT_ID_I101', 
    'LEVEL3_UNIT_ID_I102', 'LEVEL3_UNIT_ID_I103', 'LEVEL3_UNIT_ID_I104', 'LEVEL3_UNIT_ID_I105', 
    'LEVEL3_UNIT_ID_I106', 'LEVEL3_UNIT_ID_I200', 'LEVEL3_UNIT_ID_I201', 'LEVEL3_UNIT_ID_I202', 
    'LEVEL3_UNIT_ID_I301', 'LEVEL3_UNIT_ID_I302', 'LEVEL3_UNIT_ID_J000', 'LEVEL3_UNIT_ID_J0J0', 
    'LEVEL3_UNIT_ID_J100', 'LEVEL3_UNIT_ID_J101', 'LEVEL3_UNIT_ID_J102', 'LEVEL3_UNIT_ID_J103', 
    'LEVEL3_UNIT_ID_J104', 'LEVEL3_UNIT_ID_K000', 'LEVEL3_UNIT_ID_K0G0', 'LEVEL3_UNIT_ID_K0J0', 
    'LEVEL3_UNIT_ID_KCD1', 'LEVEL3_UNIT_ID_KCD2', 'LEVEL3_UNIT_ID_KCD3', 'LEVEL3_UNIT_ID_KCP1', 
    'LEVEL3_UNIT_ID_KKD0', 'LEVEL3_UNIT_ID_KKP0', 'LEVEL3_UNIT_ID_L000', 'LEVEL3_UNIT_ID_L0D1', 
    'LEVEL3_UNIT_ID_L0D2', 'LEVEL3_UNIT_ID_L0D3', 'LEVEL3_UNIT_ID_L0G0', 'LEVEL3_UNIT_ID_L0J0', 
    'LEVEL3_UNIT_ID_L0P0', 'LEVEL3_UNIT_ID_L0P3', 'LEVEL3_UNIT_ID_LCD0', 'LEVEL3_UNIT_ID_LCP0', 
    'LEVEL3_UNIT_ID_LFD0', 'LEVEL3_UNIT_ID_LFP0', 'LEVEL3_UNIT_ID_LKD0', 'LEVEL3_UNIT_ID_LKP0', 
    'LEVEL3_UNIT_ID_LWD1', 'LEVEL3_UNIT_ID_M000', 'LEVEL3_UNIT_ID_M0A0', 'LEVEL3_UNIT_ID_M0F0', 
    'LEVEL3_UNIT_ID_M0H0', 'LEVEL3_UNIT_ID_N000', 'LEVEL3_UNIT_ID_O000', 'LEVEL3_UNIT_ID_O0F0', 
    'LEVEL3_UNIT_ID_O0M0', 'LEVEL3_UNIT_ID_P000', 'LEVEL3_UNIT_ID_P0P0', 'LEVEL3_UNIT_ID_P0T0', 
    'LEVEL3_UNIT_ID_P101', 'LEVEL3_UNIT_ID_P102', 'LEVEL3_UNIT_ID_P200', 'LEVEL3_UNIT_ID_P201', 
    'LEVEL3_UNIT_ID_P202', 'LEVEL3_UNIT_ID_P203', 'LEVEL3_UNIT_ID_Q000', 'LEVEL3_UNIT_ID_QA00', 
    'LEVEL3_UNIT_ID_QA01', 'LEVEL3_UNIT_ID_QA02', 'LEVEL3_UNIT_ID_QA03', 'LEVEL3_UNIT_ID_QB00', 
    'LEVEL3_UNIT_ID_QB01', 'LEVEL3_UNIT_ID_QB02', 'LEVEL3_UNIT_ID_QC00', 'LEVEL3_UNIT_ID_QC01', 
    'LEVEL3_UNIT_ID_QC02', 'LEVEL3_UNIT_ID_QC03', 'LEVEL3_UNIT_ID_QD01', 'LEVEL3_UNIT_ID_QD02',
    'LEVEL3_UNIT_ID_QD03', 'LEVEL3_UNIT_ID_QD04', 'LEVEL3_UNIT_ID_QD05', 'LEVEL3_UNIT_ID_QD06', 
    'LEVEL3_UNIT_ID_QD07', 'LEVEL3_UNIT_ID_QD08', 'LEVEL3_UNIT_ID_QE00', 'LEVEL3_UNIT_ID_QE01', 
    'LEVEL3_UNIT_ID_QE02', 'LEVEL3_UNIT_ID_QE03', 'LEVEL3_UNIT_ID_QE04', 'LEVEL3_UNIT_ID_QE05', 
    'LEVEL3_UNIT_ID_QE06', 'LEVEL3_UNIT_ID_QE07', 'LEVEL3_UNIT_ID_QE08', 'LEVEL3_UNIT_ID_QE09', 
    'LEVEL3_UNIT_ID_QF00', 'LEVEL3_UNIT_ID_QF01', 'LEVEL3_UNIT_ID_QF02', 'LEVEL3_UNIT_ID_QF03', 
    'LEVEL3_UNIT_ID_QF04', 'LEVEL3_UNIT_ID_QF06', 'LEVEL3_UNIT_ID_QF07', 'LEVEL3_UNIT_ID_QK01', 
    'LEVEL3_UNIT_ID_QK02', 'LEVEL3_UNIT_ID_QK03', 'LEVEL3_UNIT_ID_QK04', 'LEVEL3_UNIT_ID_QK05', 
    'LEVEL3_UNIT_ID_QK06', 'LEVEL3_UNIT_ID_QK07', 'LEVEL3_UNIT_ID_QL01', 'LEVEL3_UNIT_ID_QL02', 
    'LEVEL3_UNIT_ID_QL04', 'LEVEL3_UNIT_ID_QL05', 'LEVEL3_UNIT_ID_QL06', 'LEVEL3_UNIT_ID_QL07', 
    'LEVEL3_UNIT_ID_QT01', 'LEVEL3_UNIT_ID_QT02', 'LEVEL3_UNIT_ID_QT03', 'LEVEL3_UNIT_ID_QT04', 
    'LEVEL3_UNIT_ID_QU01', 'LEVEL3_UNIT_ID_QU02', 'LEVEL3_UNIT_ID_QU03', 'LEVEL3_UNIT_ID_QU04', 
    'LEVEL3_UNIT_ID_QU05', 'LEVEL3_UNIT_ID_QU06', 'LEVEL3_UNIT_ID_QU07', 'LEVEL3_UNIT_ID_QU08', 
    'LEVEL3_UNIT_ID_QY01', 'LEVEL3_UNIT_ID_QY02', 'LEVEL3_UNIT_ID_QY03', 'LEVEL3_UNIT_ID_QY04', 
    'LEVEL3_UNIT_ID_R000', 'LEVEL3_UNIT_ID_RF00', 'LEVEL3_UNIT_ID_RF01', 'LEVEL3_UNIT_ID_S000', 
    'LEVEL3_UNIT_ID_SA00', 'LEVEL3_UNIT_ID_SA01', 'LEVEL3_UNIT_ID_SB00', 'LEVEL3_UNIT_ID_SB01', 
    'LEVEL3_UNIT_ID_SC00', 'LEVEL3_UNIT_ID_SC01', 'LEVEL3_UNIT_ID_SC02', 'LEVEL3_UNIT_ID_T000', 
    'LEVEL3_UNIT_ID_T0G0', 'LEVEL3_UNIT_ID_T0J0', 'LEVEL3_UNIT_ID_TCD1', 'LEVEL3_UNIT_ID_TCD2', 
    'LEVEL3_UNIT_ID_TCD3', 'LEVEL3_UNIT_ID_TCP1', 'LEVEL3_UNIT_ID_TKD0', 'LEVEL3_UNIT_ID_TKP0', 
    'LEVEL3_UNIT_ID_U000', 'LEVEL3_UNIT_ID_U0D0', 'LEVEL3_UNIT_ID_U0G0', 'LEVEL3_UNIT_ID_U0J0', 
    'LEVEL3_UNIT_ID_UCD0', 'LEVEL3_UNIT_ID_UCP0', 'LEVEL3_UNIT_ID_UCP1', 'LEVEL3_UNIT_ID_UCP2', 
    'LEVEL3_UNIT_ID_UCP3', 'LEVEL3_UNIT_ID_UCP4', 'LEVEL3_UNIT_ID_UCP5', 'LEVEL3_UNIT_ID_UCP6', 
    'LEVEL3_UNIT_ID_UCP7', 'LEVEL3_UNIT_ID_UCP8', 'LEVEL3_UNIT_ID_V000', 'LEVEL3_UNIT_ID_V100', 
    'LEVEL3_UNIT_ID_V101', 'LEVEL3_UNIT_ID_V102', 'LEVEL3_UNIT_ID_V103', 'LEVEL3_UNIT_ID_V104', 
    'LEVEL3_UNIT_ID_V105', 'LEVEL3_UNIT_ID_V106', 'LEVEL3_UNIT_ID_V200', 'LEVEL3_UNIT_ID_V201', 
    'LEVEL3_UNIT_ID_V300', 'LEVEL3_UNIT_ID_V301', 'LEVEL3_UNIT_ID_V401', 'LEVEL3_UNIT_ID_V402', 
    'LEVEL3_UNIT_ID_V403', 'LEVEL3_UNIT_ID_V404', 'LEVEL3_UNIT_ID_V500', 'LEVEL3_UNIT_ID_V501', 
    'LEVEL3_UNIT_ID_V502', 'LEVEL3_UNIT_ID_W000', 'LEVEL3_UNIT_ID_W100', 'LEVEL3_UNIT_ID_W101', 
    'LEVEL3_UNIT_ID_W102', 'LEVEL3_UNIT_ID_W200', 'LEVEL3_UNIT_ID_W201', 'LEVEL3_UNIT_ID_W202', 
    'LEVEL3_UNIT_ID_WA00', 'LEVEL3_UNIT_ID_WA01', 'LEVEL3_UNIT_ID_WA02', 'LEVEL3_UNIT_ID_WA03', 
    'LEVEL3_UNIT_ID_WA04', 'LEVEL3_UNIT_ID_WB00', 'LEVEL3_UNIT_ID_WB01', 'LEVEL3_UNIT_ID_WC00', 
    'LEVEL3_UNIT_ID_WC01', 'LEVEL3_UNIT_ID_WC02', 'LEVEL3_UNIT_ID_WD00', 'LEVEL3_UNIT_ID_WD01', 
    'LEVEL3_UNIT_ID_WD02', 'LEVEL3_UNIT_ID_WE00', 'LEVEL3_UNIT_ID_WE01', 'LEVEL3_UNIT_ID_WF00', 
    'LEVEL3_UNIT_ID_WF01', 'LEVEL3_UNIT_ID_WF02', 'LEVEL3_UNIT_ID_WF03', 'LEVEL3_UNIT_ID_WF04', 
    'LEVEL3_UNIT_ID_WG00', 'LEVEL3_UNIT_ID_WG01', 'LEVEL3_UNIT_ID_WG02', 'LEVEL3_UNIT_ID_WH00', 
    'LEVEL3_UNIT_ID_WH01', 'LEVEL3_UNIT_ID_WH02', 'LEVEL3_UNIT_ID_WH03', 'LEVEL3_UNIT_ID_X000', 
    'LEVEL3_UNIT_ID_X001', 'LEVEL3_UNIT_ID_X0F0', 'LEVEL3_UNIT_ID_Y000', 'LEVEL3_UNIT_ID_Y0D0', 
    'LEVEL3_UNIT_ID_Y0G0', 'LEVEL3_UNIT_ID_Y0J0', 'LEVEL3_UNIT_ID_YCD0', 'LEVEL3_UNIT_ID_YCP0', 
    'LEVEL3_UNIT_ID_YCP1', 'LEVEL3_UNIT_ID_YKD0', 'LEVEL3_UNIT_ID_YKP0', 'LEVEL3_UNIT_ID_Z000', 
    'LEVEL3_UNIT_ID_ZA01', 'LEVEL3_UNIT_ID_ZA02', 'LEVEL3_UNIT_ID_ZA03', 'LEVEL3_UNIT_ID_ZA04', 
    'LEVEL3_UNIT_ID_ZD01', 'LEVEL3_UNIT_ID_ZD02', 'LEVEL3_UNIT_ID_ZE00', 'LEVEL3_UNIT_ID_ZE01', 
    'LEVEL3_UNIT_ID_ZF00', 'LEVEL3_UNIT_ID_ZF01', 'LEVEL3_UNIT_ID_ZH01', 'LEVEL3_UNIT_ID_ZH02', 
    'LEVEL3_UNIT_ID_ZI01', 'LEVEL3_UNIT_ID_ZI02', 'LEVEL3_UNIT_ID_ZK00', 'LEVEL3_UNIT_ID_ZK01', 
    'LEVEL3_UNIT_ID_ZK02', 'LEVEL3_UNIT_ID_ZK03', 'LEVEL3_UNIT_ID_ZK04', 'LEVEL3_UNIT_ID_ZK05', 
    'LEVEL3_UNIT_ID_ZL01', 'LEVEL3_UNIT_ID_ZL02', 'LEVEL3_UNIT_ID_ZL03', 'LEVEL3_UNIT_ID_ZL04', 
    'LEVEL3_UNIT_ID_ZL05', 'LEVEL3_UNIT_ID_ZL06', 'LEVEL3_UNIT_ID_ZL07', 'LEVEL3_UNIT_ID_ZL08', 
    'LEVEL3_UNIT_ID_ZL09', 'LEVEL3_UNIT_ID_ZL10', 'LEVEL3_UNIT_ID_ZL11', 'LEVEL3_UNIT_ID_ZL12', 
    'LEVEL3_UNIT_ID_ZL13', 'LEVEL3_UNIT_ID_ZL14', 'LEVEL3_UNIT_ID_ZL15', 'LEVEL3_UNIT_ID_ZL16', 
    'LEVEL3_UNIT_ID_ZL17', 'LEVEL3_UNIT_ID_ZL18', 'LEVEL3_UNIT_ID_ZL19', 'LEVEL3_UNIT_ID_ZL22', 
    'LEVEL3_UNIT_ID_ZL23', 'LEVEL3_UNIT_ID_ZL24', 'LEVEL3_UNIT_ID_ZL25', 'LEVEL3_UNIT_ID_ZL26', 
    'LEVEL3_UNIT_ID_ZL28', 'LEVEL3_UNIT_ID_ZMF0', 'LEVEL3_UNIT_ID_ZN00', 'LEVEL3_UNIT_ID_ZN01', 
    'LEVEL3_UNIT_ID_ZP00', 'LEVEL3_UNIT_ID_ZP01', 'LEVEL3_UNIT_ID_ZP02', 'LEVEL3_UNIT_ID_ZP03', 
    'LEVEL3_UNIT_ID_ZP05', 'LEVEL3_UNIT_ID_ZQ00', 'LEVEL3_UNIT_ID_ZQ01', 'LEVEL3_UNIT_ID_ZQ02', 
    'LEVEL3_UNIT_ID_ZQ03', 'LEVEL3_UNIT_ID_ZQ04', 'LEVEL3_UNIT_ID_ZQ05', 'LEVEL3_UNIT_ID_ZQ06', 
    'LEVEL3_UNIT_ID_ZQ07', 'LEVEL3_UNIT_ID_ZS00', 'LEVEL3_UNIT_ID_ZS01', 'LEVEL3_UNIT_ID_ZS03', 
    'LEVEL3_UNIT_ID_ZS04', 'LEVEL3_UNIT_ID_ZT00', 'LEVEL3_UNIT_ID_ZT01', 'LEVEL3_UNIT_ID_ZT02', 
    'LEVEL3_UNIT_ID_ZT03', 'LEVEL3_UNIT_ID_ZT04', 'LEVEL3_UNIT_ID_ZT05', 'LEVEL2_UNIT_ID_A000', 
    'LEVEL2_UNIT_ID_AA30', 'LEVEL2_UNIT_ID_B000', 'LEVEL2_UNIT_ID_C000', 'LEVEL2_UNIT_ID_D000', 
    'LEVEL2_UNIT_ID_E000', 'LEVEL2_UNIT_ID_F000', 'LEVEL2_UNIT_ID_G000', 'LEVEL2_UNIT_ID_G100', 
    'LEVEL2_UNIT_ID_G200', 'LEVEL2_UNIT_ID_GB00', 'LEVEL2_UNIT_ID_GC00', 'LEVEL2_UNIT_ID_GD00', 
    'LEVEL2_UNIT_ID_GE00', 'LEVEL2_UNIT_ID_GF00', 'LEVEL2_UNIT_ID_GG00', 'LEVEL2_UNIT_ID_GH00', 
    'LEVEL2_UNIT_ID_GI00', 'LEVEL2_UNIT_ID_H000', 'LEVEL2_UNIT_ID_I000', 'LEVEL2_UNIT_ID_I100', 
    'LEVEL2_UNIT_ID_I200', 'LEVEL2_UNIT_ID_I300', 'LEVEL2_UNIT_ID_J000', 'LEVEL2_UNIT_ID_J100', 
    'LEVEL2_UNIT_ID_K000', 'LEVEL2_UNIT_ID_L000', 'LEVEL2_UNIT_ID_M000', 'LEVEL2_UNIT_ID_N000', 
    'LEVEL2_UNIT_ID_O000', 'LEVEL2_UNIT_ID_P000', 'LEVEL2_UNIT_ID_P200', 'LEVEL2_UNIT_ID_Q000', 
    'LEVEL2_UNIT_ID_QA00', 'LEVEL2_UNIT_ID_QB00', 'LEVEL2_UNIT_ID_QC00', 'LEVEL2_UNIT_ID_QE00', 
    'LEVEL2_UNIT_ID_QF00', 'LEVEL2_UNIT_ID_R000', 'LEVEL2_UNIT_ID_RF00', 'LEVEL2_UNIT_ID_S000', 
    'LEVEL2_UNIT_ID_SA00', 'LEVEL2_UNIT_ID_SB00', 'LEVEL2_UNIT_ID_SC00', 'LEVEL2_UNIT_ID_T000', 
    'LEVEL2_UNIT_ID_U000', 'LEVEL2_UNIT_ID_V000', 'LEVEL2_UNIT_ID_V100', 'LEVEL2_UNIT_ID_V200', 
    'LEVEL2_UNIT_ID_V300', 'LEVEL2_UNIT_ID_V400', 'LEVEL2_UNIT_ID_V500', 'LEVEL2_UNIT_ID_W000', 
    'LEVEL2_UNIT_ID_W100', 'LEVEL2_UNIT_ID_W200', 'LEVEL2_UNIT_ID_WA00', 'LEVEL2_UNIT_ID_WB00', 
    'LEVEL2_UNIT_ID_WC00', 'LEVEL2_UNIT_ID_WD00', 'LEVEL2_UNIT_ID_WE00', 'LEVEL2_UNIT_ID_WF00', 
    'LEVEL2_UNIT_ID_WG00', 'LEVEL2_UNIT_ID_WH00', 'LEVEL2_UNIT_ID_X000', 'LEVEL2_UNIT_ID_Y000', 
    'LEVEL2_UNIT_ID_Z000', 'LEVEL2_UNIT_ID_ZA00', 'LEVEL2_UNIT_ID_ZE00', 'LEVEL2_UNIT_ID_ZK00', 
    'LEVEL2_UNIT_ID_ZN00', 'LEVEL2_UNIT_ID_ZP00', 'LEVEL2_UNIT_ID_ZQ00', 'LEVEL2_UNIT_ID_ZS00', 
    'LEVEL2_UNIT_ID_ZT00', 'LEVEL1_UNIT_ID_AA00', 'LEVEL1_UNIT_ID_G000', 'LEVEL1_UNIT_ID_N000', 
    'LEVEL1_UNIT_ID_Q000', 'LEVEL1_UNIT_ID_R000', 'LEVEL1_UNIT_ID_S000', 'LEVEL1_UNIT_ID_V000', 
    'LEVEL1_UNIT_ID_W000', 'LEVEL1_UNIT_ID_Z000', 'interval_year_y', 'promotion_x', 'promotion_y', 
    'promotion_total', '3year_promotion', '3_5year_promotion', '5up_year_promotion', '3year_promotion_new', 
    '3_5year_promotion_new', '5up_year_promotion_new'
]

# 檢查哪些列實際存在於 df_attrition_ped_2_2001 中
existing_columns = [col for col in columns_to_select if col in df_attrition_ped_2_2001.columns]

# 創建新的 DataFrame，只使用實際存在的列
df_attrition_ped_2_0807 = df_attrition_ped_2_2001.loc[:, ~df_attrition_ped_2_2001.columns.duplicated()][existing_columns]

# 如果需要，可以再次重置索引
df_attrition_ped_2_0807 = df_attrition_ped_2_0807.reset_index(drop=True)

#df_attrition_ped_2_0807.to_csv('df_attrition_ped_2_0807.csv', encoding='utf-8')
# 顯示結果
df_attrition_ped_2_0807


# In[28]:


df_attrition_ped_2_0808 = pd.DataFrame(df_attrition_ped_2_0807,columns=['EMP_NO', 'EMP_NAME', 'BIRTH_DATE', 'ID_NO', 'SEX_FLAG', 'ENTER_DATE', 'BEGIN_DATE', 'PROVINCE', 'CITY', 'BIRTH_ZIP', 
    'BIRTH_ADDR', 'COM_ZIP', 'EMP_STATUS', 'START_DATE', 'SEQ_NO', 'PREVIOUS_SEQ_NO', 'NEXT_SEQ_NO', 'END_DATE',
    'CHANGE_TYPE', 'EMP_TYPE', 'EDUCATION', 'DEPT_ID', 'STORE_NO', 'TITLE_ID', 'TITLE_DATE', 'FUNC_ID', 'FUNC_DATE', 
    'JOBGRADE_ID', 'JOBLEVEL_ID', 'GRADE_DATE', 'CHANGE_NO', 'UPD_TIME', 'UNIT_TYPE', 'DEPT_LEVEL', 'EXIST_FLAG', 
    'IS_DC_CENTER', 'LEVEL2_IS_DC_CENTER', 'ACTUAL_PARENT_UNIT_ID', 'SLRY_UNIT_ID', 'age', 'interval', 
    'interval_year_x', 'UNIT_ID_A000', 'UNIT_ID_A001', 'UNIT_ID_A0B0', 'UNIT_ID_A0C0', 'UNIT_ID_A0M0', 
    'UNIT_ID_A0T0', 'UNIT_ID_AA30', 'UNIT_ID_AA31', 'UNIT_ID_AA32', 'UNIT_ID_B0P0', 'UNIT_ID_C000', 
    'UNIT_ID_C001', 'UNIT_ID_C002', 'UNIT_ID_C003', 'UNIT_ID_C004', 'UNIT_ID_D000', 'UNIT_ID_D0D1', 
    'UNIT_ID_D0D2', 'UNIT_ID_D0G0', 'UNIT_ID_D0J0', 'UNIT_ID_DBP0', 'UNIT_ID_DCD0', 'UNIT_ID_DCP0', 
    'UNIT_ID_DFD0', 'UNIT_ID_DFP0', 'UNIT_ID_DHD0', 'UNIT_ID_DHG0', 'UNIT_ID_DHP0', 'UNIT_ID_DKD0', 
    'UNIT_ID_DKP0', 'UNIT_ID_DKP1', 'UNIT_ID_E000', 'UNIT_ID_E0G0', 'UNIT_ID_E0H0', 'UNIT_ID_E0I0', 
    'UNIT_ID_E0J0', 'UNIT_ID_E0P0', 'UNIT_ID_E0Q0', 'UNIT_ID_E0R0', 'UNIT_ID_F000', 'UNIT_ID_F0A0', 
    'UNIT_ID_F0F0', 'UNIT_ID_F0T0', 'UNIT_ID_G000', 'UNIT_ID_G100', 'UNIT_ID_G101', 'UNIT_ID_G102',
    'UNIT_ID_G103', 'UNIT_ID_G104', 'UNIT_ID_G105', 'UNIT_ID_G106', 'UNIT_ID_G200', 'UNIT_ID_G201', 
    'UNIT_ID_G202', 'UNIT_ID_G203', 'UNIT_ID_GA01', 'UNIT_ID_GA02', 'UNIT_ID_GA03', 'UNIT_ID_GB00', 
    'UNIT_ID_GB01', 'UNIT_ID_GC00', 'UNIT_ID_GC01', 'UNIT_ID_GC02', 'UNIT_ID_GC03', 'UNIT_ID_GD00',
    'UNIT_ID_GD01', 'UNIT_ID_GD02', 'UNIT_ID_GE01', 'UNIT_ID_GE02', 'UNIT_ID_GE03', 'UNIT_ID_GF00', 
    'UNIT_ID_GF01', 'UNIT_ID_GF02', 'UNIT_ID_GG00', 'UNIT_ID_GG01', 'UNIT_ID_GH00', 'UNIT_ID_GH01', 
    'UNIT_ID_GH02', 'UNIT_ID_GI00', 'UNIT_ID_GI01', 'UNIT_ID_GI02', 'UNIT_ID_GI03', 'UNIT_ID_GI04', 
    'UNIT_ID_H000', 'UNIT_ID_H0G0', 'UNIT_ID_H0J0', 'UNIT_ID_HCD0', 'UNIT_ID_HCP0', 'UNIT_ID_I000', 
    'UNIT_ID_I0E0', 'UNIT_ID_I0P0', 'UNIT_ID_I0S0', 'UNIT_ID_I100', 'UNIT_ID_I101', 'UNIT_ID_I102', 
    'UNIT_ID_I103', 'UNIT_ID_I104', 'UNIT_ID_I105', 'UNIT_ID_I106', 'UNIT_ID_I200', 'UNIT_ID_I201', 
    'UNIT_ID_I202', 'UNIT_ID_I301', 'UNIT_ID_I302', 'UNIT_ID_J000', 'UNIT_ID_J0J0', 'UNIT_ID_J100', 
    'UNIT_ID_J101', 'UNIT_ID_J102', 'UNIT_ID_J103', 'UNIT_ID_J104', 'UNIT_ID_K000', 'UNIT_ID_K0G0', 
    'UNIT_ID_K0J0', 'UNIT_ID_KCD1', 'UNIT_ID_KCD2', 'UNIT_ID_KCD3', 'UNIT_ID_KCP1', 'UNIT_ID_KKD0', 
    'UNIT_ID_KKP0', 'UNIT_ID_L000', 'UNIT_ID_L0D1', 'UNIT_ID_L0D2', 'UNIT_ID_L0D3', 'UNIT_ID_L0G0', 
    'UNIT_ID_L0J0', 'UNIT_ID_L0P0', 'UNIT_ID_L0P3', 'UNIT_ID_LCD0', 'UNIT_ID_LCP0', 'UNIT_ID_LFD0', 
    'UNIT_ID_LFP0', 'UNIT_ID_LKD0', 'UNIT_ID_LKP0', 'UNIT_ID_LWD1', 'UNIT_ID_M000', 'UNIT_ID_M0A0', 
    'UNIT_ID_M0F0', 'UNIT_ID_M0H0', 'UNIT_ID_N000', 'UNIT_ID_O000', 'UNIT_ID_O0F0', 'UNIT_ID_O0M0', 
    'UNIT_ID_P000', 'UNIT_ID_P0P0', 'UNIT_ID_P0T0', 'UNIT_ID_P101', 'UNIT_ID_P102', 'UNIT_ID_P200', 
    'UNIT_ID_P201', 'UNIT_ID_P202', 'UNIT_ID_P203', 'UNIT_ID_Q000', 'UNIT_ID_QA00', 'UNIT_ID_QA01', 
    'UNIT_ID_QA02', 'UNIT_ID_QA03', 'UNIT_ID_QB00', 'UNIT_ID_QB01', 'UNIT_ID_QB02', 'UNIT_ID_QC00', 
    'UNIT_ID_QC01', 'UNIT_ID_QC02', 'UNIT_ID_QC03', 'UNIT_ID_QD01', 'UNIT_ID_QD02', 'UNIT_ID_QD03', 
    'UNIT_ID_QD04', 'UNIT_ID_QD05', 'UNIT_ID_QD06', 'UNIT_ID_QD07', 'UNIT_ID_QD08', 'UNIT_ID_QE00', 
    'UNIT_ID_QE01', 'UNIT_ID_QE02', 'UNIT_ID_QE03', 'UNIT_ID_QE04', 'UNIT_ID_QE05', 'UNIT_ID_QE06', 
    'UNIT_ID_QE07', 'UNIT_ID_QE08', 'UNIT_ID_QE09', 'UNIT_ID_QF00', 'UNIT_ID_QF01', 'UNIT_ID_QF02', 
    'UNIT_ID_QF03', 'UNIT_ID_QF04', 'UNIT_ID_QF06', 'UNIT_ID_QF07', 'UNIT_ID_QK01', 'UNIT_ID_QK02', 
    'UNIT_ID_QK03', 'UNIT_ID_QK04', 'UNIT_ID_QK05', 'UNIT_ID_QK06', 'UNIT_ID_QK07', 'UNIT_ID_QL01', 
    'UNIT_ID_QL02', 'UNIT_ID_QL04', 'UNIT_ID_QL05', 'UNIT_ID_QL06', 'UNIT_ID_QL07', 'UNIT_ID_QT01', 
    'UNIT_ID_QT02', 'UNIT_ID_QT03', 'UNIT_ID_QT04', 'UNIT_ID_QU01', 'UNIT_ID_QU02', 'UNIT_ID_QU03', 
    'UNIT_ID_QU04', 'UNIT_ID_QU05', 'UNIT_ID_QU06', 'UNIT_ID_QU07', 'UNIT_ID_QU08', 'UNIT_ID_QY01', 
    'UNIT_ID_QY02', 'UNIT_ID_QY03', 'UNIT_ID_QY04', 'UNIT_ID_R000', 'UNIT_ID_RF00', 'UNIT_ID_RF01', 
    'UNIT_ID_S000', 'UNIT_ID_SA00', 'UNIT_ID_SA01', 'UNIT_ID_SB00', 'UNIT_ID_SB01', 'UNIT_ID_SC00', 
    'UNIT_ID_SC01', 'UNIT_ID_SC02', 'UNIT_ID_T000', 'UNIT_ID_T0G0', 'UNIT_ID_T0J0', 'UNIT_ID_TCD1', 
    'UNIT_ID_TCD2', 'UNIT_ID_TCD3', 'UNIT_ID_TCP1', 'UNIT_ID_TKD0', 'UNIT_ID_TKP0', 'UNIT_ID_U000', 
    'UNIT_ID_U0D0', 'UNIT_ID_U0G0', 'UNIT_ID_U0J0', 'UNIT_ID_UCD0', 'UNIT_ID_UCP0', 'UNIT_ID_UCP1', 
    'UNIT_ID_UCP2', 'UNIT_ID_UCP3', 'UNIT_ID_UCP4', 'UNIT_ID_UCP5', 'UNIT_ID_UCP6', 'UNIT_ID_UCP7', 
    'UNIT_ID_UCP8', 'UNIT_ID_V000', 'UNIT_ID_V100', 'UNIT_ID_V101', 'UNIT_ID_V102', 'UNIT_ID_V103', 
    'UNIT_ID_V104', 'UNIT_ID_V105', 'UNIT_ID_V106', 'UNIT_ID_V200', 'UNIT_ID_V201', 'UNIT_ID_V300', 
    'UNIT_ID_V301', 'UNIT_ID_V401', 'UNIT_ID_V402', 'UNIT_ID_V403', 'UNIT_ID_V404', 'UNIT_ID_V500', 
    'UNIT_ID_V501', 'UNIT_ID_V502', 'UNIT_ID_W000', 'UNIT_ID_W100', 'UNIT_ID_W101', 'UNIT_ID_W102', 
    'UNIT_ID_W200', 'UNIT_ID_W201', 'UNIT_ID_W202', 'UNIT_ID_WA00', 'UNIT_ID_WA01', 'UNIT_ID_WA02', 
    'UNIT_ID_WA03', 'UNIT_ID_WA04', 'UNIT_ID_WB00', 'UNIT_ID_WB01', 'UNIT_ID_WC00', 'UNIT_ID_WC01', 
    'UNIT_ID_WC02', 'UNIT_ID_WD00', 'UNIT_ID_WD01', 'UNIT_ID_WD02', 'UNIT_ID_WE00', 'UNIT_ID_WE01', 
    'UNIT_ID_WF00', 'UNIT_ID_WF01', 'UNIT_ID_WF02', 'UNIT_ID_WF03', 'UNIT_ID_WF04', 'UNIT_ID_WG00', 
    'UNIT_ID_WG01', 'UNIT_ID_WG02', 'UNIT_ID_WH00', 'UNIT_ID_WH01', 'UNIT_ID_WH02', 'UNIT_ID_WH03', 
    'UNIT_ID_X000', 'UNIT_ID_X001', 'UNIT_ID_X0F0', 'UNIT_ID_Y000', 'UNIT_ID_Y0D0', 'UNIT_ID_Y0G0', 
    'UNIT_ID_Y0J0', 'UNIT_ID_YCD0', 'UNIT_ID_YCP0', 'UNIT_ID_YCP1', 'UNIT_ID_YKD0', 'UNIT_ID_YKP0', 
    'UNIT_ID_Z000', 'UNIT_ID_ZA01', 'UNIT_ID_ZA02', 'UNIT_ID_ZA03', 'UNIT_ID_ZA04', 'UNIT_ID_ZD01', 
    'UNIT_ID_ZD02', 'UNIT_ID_ZE00', 'UNIT_ID_ZE01', 'UNIT_ID_ZF00', 'UNIT_ID_ZF01', 'UNIT_ID_ZH01', 
    'UNIT_ID_ZH02', 'UNIT_ID_ZI01', 'UNIT_ID_ZI02', 'UNIT_ID_ZK00', 'UNIT_ID_ZK01', 'UNIT_ID_ZK02', 
    'UNIT_ID_ZK03', 'UNIT_ID_ZK04', 'UNIT_ID_ZK05', 'UNIT_ID_ZL01', 'UNIT_ID_ZL02', 'UNIT_ID_ZL03', 
    'UNIT_ID_ZL04', 'UNIT_ID_ZL05', 'UNIT_ID_ZL06', 'UNIT_ID_ZL07', 'UNIT_ID_ZL08', 'UNIT_ID_ZL09', 
    'UNIT_ID_ZL10', 'UNIT_ID_ZL11', 'UNIT_ID_ZL12', 'UNIT_ID_ZL13', 'UNIT_ID_ZL14', 'UNIT_ID_ZL15', 
    'UNIT_ID_ZL16', 'UNIT_ID_ZL17', 'UNIT_ID_ZL18', 'UNIT_ID_ZL19', 'UNIT_ID_ZL22', 'UNIT_ID_ZL23', 
    'UNIT_ID_ZL24', 'UNIT_ID_ZL25', 'UNIT_ID_ZL26', 'UNIT_ID_ZL28', 'UNIT_ID_ZMF0', 'UNIT_ID_ZN00', 
    'UNIT_ID_ZN01', 'UNIT_ID_ZP00', 'UNIT_ID_ZP01', 'UNIT_ID_ZP02', 'UNIT_ID_ZP03', 'UNIT_ID_ZP05', 
    'UNIT_ID_ZQ00', 'UNIT_ID_ZQ01', 'UNIT_ID_ZQ02', 'UNIT_ID_ZQ03', 'UNIT_ID_ZQ04', 'UNIT_ID_ZQ05', 
    'UNIT_ID_ZQ06', 'UNIT_ID_ZQ07', 'UNIT_ID_ZS00', 'UNIT_ID_ZS01', 'UNIT_ID_ZS03', 'UNIT_ID_ZS04', 
    'UNIT_ID_ZT00', 'UNIT_ID_ZT01', 'UNIT_ID_ZT02', 'UNIT_ID_ZT03', 'UNIT_ID_ZT04', 'UNIT_ID_ZT05', 
    'PARENT_UNIT_ID_A000', 'PARENT_UNIT_ID_AA30', 'PARENT_UNIT_ID_B000', 'PARENT_UNIT_ID_C000', 
    'PARENT_UNIT_ID_D000', 'PARENT_UNIT_ID_E000', 'PARENT_UNIT_ID_F000', 'PARENT_UNIT_ID_G000', 
    'PARENT_UNIT_ID_G100', 'PARENT_UNIT_ID_G200', 'PARENT_UNIT_ID_GB00', 'PARENT_UNIT_ID_GC00', 
    'PARENT_UNIT_ID_GD00', 'PARENT_UNIT_ID_GE00', 'PARENT_UNIT_ID_GF00', 'PARENT_UNIT_ID_GG00', 
    'PARENT_UNIT_ID_GH00', 'PARENT_UNIT_ID_GI00', 'PARENT_UNIT_ID_H000', 'PARENT_UNIT_ID_I000', 
    'PARENT_UNIT_ID_I100', 'PARENT_UNIT_ID_I200', 'PARENT_UNIT_ID_I300', 'PARENT_UNIT_ID_J000', 
    'PARENT_UNIT_ID_J100', 'PARENT_UNIT_ID_K000', 'PARENT_UNIT_ID_L000', 'PARENT_UNIT_ID_M000', 
    'PARENT_UNIT_ID_N000', 'PARENT_UNIT_ID_O000', 'PARENT_UNIT_ID_P000', 'PARENT_UNIT_ID_P200', 
    'PARENT_UNIT_ID_Q000', 'PARENT_UNIT_ID_QA00', 'PARENT_UNIT_ID_QB00', 'PARENT_UNIT_ID_QC00', 
    'PARENT_UNIT_ID_QE00', 'PARENT_UNIT_ID_QF00', 'PARENT_UNIT_ID_R000', 'PARENT_UNIT_ID_RF00', 
    'PARENT_UNIT_ID_S000', 'PARENT_UNIT_ID_SA00', 'PARENT_UNIT_ID_SB00', 'PARENT_UNIT_ID_SC00', 
    'PARENT_UNIT_ID_T000', 'PARENT_UNIT_ID_U000', 'PARENT_UNIT_ID_V000', 'PARENT_UNIT_ID_V100', 
    'PARENT_UNIT_ID_V200', 'PARENT_UNIT_ID_V300', 'PARENT_UNIT_ID_V400', 'PARENT_UNIT_ID_V500', 
    'PARENT_UNIT_ID_W000', 'PARENT_UNIT_ID_W100', 'PARENT_UNIT_ID_W200', 'PARENT_UNIT_ID_WA00', 
    'PARENT_UNIT_ID_WB00', 'PARENT_UNIT_ID_WC00', 'PARENT_UNIT_ID_WD00', 'PARENT_UNIT_ID_WE00', 
    'PARENT_UNIT_ID_WF00', 'PARENT_UNIT_ID_WG00', 'PARENT_UNIT_ID_WH00', 'PARENT_UNIT_ID_X000', 
    'PARENT_UNIT_ID_Y000', 'PARENT_UNIT_ID_Z000', 'PARENT_UNIT_ID_ZA00', 'PARENT_UNIT_ID_ZE00', 
    'PARENT_UNIT_ID_ZK00', 'PARENT_UNIT_ID_ZN00', 'PARENT_UNIT_ID_ZP00', 'PARENT_UNIT_ID_ZQ00', 
    'PARENT_UNIT_ID_ZS00', 'PARENT_UNIT_ID_ZT00', 'LEVEL3_UNIT_ID_A000', 'LEVEL3_UNIT_ID_A001', 
    'LEVEL3_UNIT_ID_A0B0', 'LEVEL3_UNIT_ID_A0C0', 'LEVEL3_UNIT_ID_A0M0', 'LEVEL3_UNIT_ID_A0T0', 
    'LEVEL3_UNIT_ID_AA30', 'LEVEL3_UNIT_ID_AA31', 'LEVEL3_UNIT_ID_AA32', 'LEVEL3_UNIT_ID_B0P0', 
    'LEVEL3_UNIT_ID_C000', 'LEVEL3_UNIT_ID_C001', 'LEVEL3_UNIT_ID_C002', 'LEVEL3_UNIT_ID_C003', 
    'LEVEL3_UNIT_ID_C004', 'LEVEL3_UNIT_ID_D000', 'LEVEL3_UNIT_ID_D0D1', 'LEVEL3_UNIT_ID_D0D2', 
    'LEVEL3_UNIT_ID_D0G0', 'LEVEL3_UNIT_ID_D0J0', 'LEVEL3_UNIT_ID_DBP0', 'LEVEL3_UNIT_ID_DCD0', 
    'LEVEL3_UNIT_ID_DCP0', 'LEVEL3_UNIT_ID_DFD0', 'LEVEL3_UNIT_ID_DFP0', 'LEVEL3_UNIT_ID_DHD0', 
    'LEVEL3_UNIT_ID_DHG0', 'LEVEL3_UNIT_ID_DHP0', 'LEVEL3_UNIT_ID_DKD0', 'LEVEL3_UNIT_ID_DKP0', 
    'LEVEL3_UNIT_ID_DKP1', 'LEVEL3_UNIT_ID_E000', 'LEVEL3_UNIT_ID_E0G0', 'LEVEL3_UNIT_ID_E0H0', 
    'LEVEL3_UNIT_ID_E0I0', 'LEVEL3_UNIT_ID_E0J0', 'LEVEL3_UNIT_ID_E0P0', 'LEVEL3_UNIT_ID_E0Q0', 
    'LEVEL3_UNIT_ID_E0R0', 'LEVEL3_UNIT_ID_F000', 'LEVEL3_UNIT_ID_F0A0', 'LEVEL3_UNIT_ID_F0F0', 
    'LEVEL3_UNIT_ID_F0T0', 'LEVEL3_UNIT_ID_G000', 'LEVEL3_UNIT_ID_G100', 'LEVEL3_UNIT_ID_G101', 
    'LEVEL3_UNIT_ID_G102', 'LEVEL3_UNIT_ID_G103', 'LEVEL3_UNIT_ID_G104', 'LEVEL3_UNIT_ID_G105', 
    'LEVEL3_UNIT_ID_G106', 'LEVEL3_UNIT_ID_G200', 'LEVEL3_UNIT_ID_G201', 'LEVEL3_UNIT_ID_G202', 
    'LEVEL3_UNIT_ID_G203', 'LEVEL3_UNIT_ID_GA01', 'LEVEL3_UNIT_ID_GA02', 'LEVEL3_UNIT_ID_GA03', 
    'LEVEL3_UNIT_ID_GB00', 'LEVEL3_UNIT_ID_GB01', 'LEVEL3_UNIT_ID_GC00', 'LEVEL3_UNIT_ID_GC01', 
    'LEVEL3_UNIT_ID_GC02', 'LEVEL3_UNIT_ID_GC03', 'LEVEL3_UNIT_ID_GD00', 'LEVEL3_UNIT_ID_GD01', 
    'LEVEL3_UNIT_ID_GD02', 'LEVEL3_UNIT_ID_GE01', 'LEVEL3_UNIT_ID_GE02', 'LEVEL3_UNIT_ID_GE03', 
    'LEVEL3_UNIT_ID_GF00', 'LEVEL3_UNIT_ID_GF01', 'LEVEL3_UNIT_ID_GF02', 'LEVEL3_UNIT_ID_GG00', 
    'LEVEL3_UNIT_ID_GG01', 'LEVEL3_UNIT_ID_GH00', 'LEVEL3_UNIT_ID_GH01', 'LEVEL3_UNIT_ID_GH02', 
    'LEVEL3_UNIT_ID_GI00', 'LEVEL3_UNIT_ID_GI01', 'LEVEL3_UNIT_ID_GI02', 'LEVEL3_UNIT_ID_GI03', 
    'LEVEL3_UNIT_ID_GI04', 'LEVEL3_UNIT_ID_H000', 'LEVEL3_UNIT_ID_H0G0', 'LEVEL3_UNIT_ID_H0J0', 
    'LEVEL3_UNIT_ID_HCD0', 'LEVEL3_UNIT_ID_HCP0', 'LEVEL3_UNIT_ID_I000', 'LEVEL3_UNIT_ID_I0E0', 
    'LEVEL3_UNIT_ID_I0P0', 'LEVEL3_UNIT_ID_I0S0', 'LEVEL3_UNIT_ID_I100', 'LEVEL3_UNIT_ID_I101', 
    'LEVEL3_UNIT_ID_I102', 'LEVEL3_UNIT_ID_I103', 'LEVEL3_UNIT_ID_I104', 'LEVEL3_UNIT_ID_I105', 
    'LEVEL3_UNIT_ID_I106', 'LEVEL3_UNIT_ID_I200', 'LEVEL3_UNIT_ID_I201', 'LEVEL3_UNIT_ID_I202', 
    'LEVEL3_UNIT_ID_I301', 'LEVEL3_UNIT_ID_I302', 'LEVEL3_UNIT_ID_J000', 'LEVEL3_UNIT_ID_J0J0', 
    'LEVEL3_UNIT_ID_J100', 'LEVEL3_UNIT_ID_J101', 'LEVEL3_UNIT_ID_J102', 'LEVEL3_UNIT_ID_J103', 
    'LEVEL3_UNIT_ID_J104', 'LEVEL3_UNIT_ID_K000', 'LEVEL3_UNIT_ID_K0G0', 'LEVEL3_UNIT_ID_K0J0', 
    'LEVEL3_UNIT_ID_KCD1', 'LEVEL3_UNIT_ID_KCD2', 'LEVEL3_UNIT_ID_KCD3', 'LEVEL3_UNIT_ID_KCP1', 
    'LEVEL3_UNIT_ID_KKD0', 'LEVEL3_UNIT_ID_KKP0', 'LEVEL3_UNIT_ID_L000', 'LEVEL3_UNIT_ID_L0D1', 
    'LEVEL3_UNIT_ID_L0D2', 'LEVEL3_UNIT_ID_L0D3', 'LEVEL3_UNIT_ID_L0G0', 'LEVEL3_UNIT_ID_L0J0', 
    'LEVEL3_UNIT_ID_L0P0', 'LEVEL3_UNIT_ID_L0P3', 'LEVEL3_UNIT_ID_LCD0', 'LEVEL3_UNIT_ID_LCP0', 
    'LEVEL3_UNIT_ID_LFD0', 'LEVEL3_UNIT_ID_LFP0', 'LEVEL3_UNIT_ID_LKD0', 'LEVEL3_UNIT_ID_LKP0', 
    'LEVEL3_UNIT_ID_LWD1', 'LEVEL3_UNIT_ID_M000', 'LEVEL3_UNIT_ID_M0A0', 'LEVEL3_UNIT_ID_M0F0', 
    'LEVEL3_UNIT_ID_M0H0', 'LEVEL3_UNIT_ID_N000', 'LEVEL3_UNIT_ID_O000', 'LEVEL3_UNIT_ID_O0F0', 
    'LEVEL3_UNIT_ID_O0M0', 'LEVEL3_UNIT_ID_P000', 'LEVEL3_UNIT_ID_P0P0', 'LEVEL3_UNIT_ID_P0T0', 
    'LEVEL3_UNIT_ID_P101', 'LEVEL3_UNIT_ID_P102', 'LEVEL3_UNIT_ID_P200', 'LEVEL3_UNIT_ID_P201', 
    'LEVEL3_UNIT_ID_P202', 'LEVEL3_UNIT_ID_P203', 'LEVEL3_UNIT_ID_Q000', 'LEVEL3_UNIT_ID_QA00', 
    'LEVEL3_UNIT_ID_QA01', 'LEVEL3_UNIT_ID_QA02', 'LEVEL3_UNIT_ID_QA03', 'LEVEL3_UNIT_ID_QB00', 
    'LEVEL3_UNIT_ID_QB01', 'LEVEL3_UNIT_ID_QB02', 'LEVEL3_UNIT_ID_QC00', 'LEVEL3_UNIT_ID_QC01', 
    'LEVEL3_UNIT_ID_QC02', 'LEVEL3_UNIT_ID_QC03', 'LEVEL3_UNIT_ID_QD01', 'LEVEL3_UNIT_ID_QD02',
    'LEVEL3_UNIT_ID_QD03', 'LEVEL3_UNIT_ID_QD04', 'LEVEL3_UNIT_ID_QD05', 'LEVEL3_UNIT_ID_QD06', 
    'LEVEL3_UNIT_ID_QD07', 'LEVEL3_UNIT_ID_QD08', 'LEVEL3_UNIT_ID_QE00', 'LEVEL3_UNIT_ID_QE01', 
    'LEVEL3_UNIT_ID_QE02', 'LEVEL3_UNIT_ID_QE03', 'LEVEL3_UNIT_ID_QE04', 'LEVEL3_UNIT_ID_QE05', 
    'LEVEL3_UNIT_ID_QE06', 'LEVEL3_UNIT_ID_QE07', 'LEVEL3_UNIT_ID_QE08', 'LEVEL3_UNIT_ID_QE09', 
    'LEVEL3_UNIT_ID_QF00', 'LEVEL3_UNIT_ID_QF01', 'LEVEL3_UNIT_ID_QF02', 'LEVEL3_UNIT_ID_QF03', 
    'LEVEL3_UNIT_ID_QF04', 'LEVEL3_UNIT_ID_QF06', 'LEVEL3_UNIT_ID_QF07', 'LEVEL3_UNIT_ID_QK01', 
    'LEVEL3_UNIT_ID_QK02', 'LEVEL3_UNIT_ID_QK03', 'LEVEL3_UNIT_ID_QK04', 'LEVEL3_UNIT_ID_QK05', 
    'LEVEL3_UNIT_ID_QK06', 'LEVEL3_UNIT_ID_QK07', 'LEVEL3_UNIT_ID_QL01', 'LEVEL3_UNIT_ID_QL02', 
    'LEVEL3_UNIT_ID_QL04', 'LEVEL3_UNIT_ID_QL05', 'LEVEL3_UNIT_ID_QL06', 'LEVEL3_UNIT_ID_QL07', 
    'LEVEL3_UNIT_ID_QT01', 'LEVEL3_UNIT_ID_QT02', 'LEVEL3_UNIT_ID_QT03', 'LEVEL3_UNIT_ID_QT04', 
    'LEVEL3_UNIT_ID_QU01', 'LEVEL3_UNIT_ID_QU02', 'LEVEL3_UNIT_ID_QU03', 'LEVEL3_UNIT_ID_QU04', 
    'LEVEL3_UNIT_ID_QU05', 'LEVEL3_UNIT_ID_QU06', 'LEVEL3_UNIT_ID_QU07', 'LEVEL3_UNIT_ID_QU08', 
    'LEVEL3_UNIT_ID_QY01', 'LEVEL3_UNIT_ID_QY02', 'LEVEL3_UNIT_ID_QY03', 'LEVEL3_UNIT_ID_QY04', 
    'LEVEL3_UNIT_ID_R000', 'LEVEL3_UNIT_ID_RF00', 'LEVEL3_UNIT_ID_RF01', 'LEVEL3_UNIT_ID_S000', 
    'LEVEL3_UNIT_ID_SA00', 'LEVEL3_UNIT_ID_SA01', 'LEVEL3_UNIT_ID_SB00', 'LEVEL3_UNIT_ID_SB01', 
    'LEVEL3_UNIT_ID_SC00', 'LEVEL3_UNIT_ID_SC01', 'LEVEL3_UNIT_ID_SC02', 'LEVEL3_UNIT_ID_T000', 
    'LEVEL3_UNIT_ID_T0G0', 'LEVEL3_UNIT_ID_T0J0', 'LEVEL3_UNIT_ID_TCD1', 'LEVEL3_UNIT_ID_TCD2', 
    'LEVEL3_UNIT_ID_TCD3', 'LEVEL3_UNIT_ID_TCP1', 'LEVEL3_UNIT_ID_TKD0', 'LEVEL3_UNIT_ID_TKP0', 
    'LEVEL3_UNIT_ID_U000', 'LEVEL3_UNIT_ID_U0D0', 'LEVEL3_UNIT_ID_U0G0', 'LEVEL3_UNIT_ID_U0J0', 
    'LEVEL3_UNIT_ID_UCD0', 'LEVEL3_UNIT_ID_UCP0', 'LEVEL3_UNIT_ID_UCP1', 'LEVEL3_UNIT_ID_UCP2', 
    'LEVEL3_UNIT_ID_UCP3', 'LEVEL3_UNIT_ID_UCP4', 'LEVEL3_UNIT_ID_UCP5', 'LEVEL3_UNIT_ID_UCP6', 
    'LEVEL3_UNIT_ID_UCP7', 'LEVEL3_UNIT_ID_UCP8', 'LEVEL3_UNIT_ID_V000', 'LEVEL3_UNIT_ID_V100', 
    'LEVEL3_UNIT_ID_V101', 'LEVEL3_UNIT_ID_V102', 'LEVEL3_UNIT_ID_V103', 'LEVEL3_UNIT_ID_V104', 
    'LEVEL3_UNIT_ID_V105', 'LEVEL3_UNIT_ID_V106', 'LEVEL3_UNIT_ID_V200', 'LEVEL3_UNIT_ID_V201', 
    'LEVEL3_UNIT_ID_V300', 'LEVEL3_UNIT_ID_V301', 'LEVEL3_UNIT_ID_V401', 'LEVEL3_UNIT_ID_V402', 
    'LEVEL3_UNIT_ID_V403', 'LEVEL3_UNIT_ID_V404', 'LEVEL3_UNIT_ID_V500', 'LEVEL3_UNIT_ID_V501', 
    'LEVEL3_UNIT_ID_V502', 'LEVEL3_UNIT_ID_W000', 'LEVEL3_UNIT_ID_W100', 'LEVEL3_UNIT_ID_W101', 
    'LEVEL3_UNIT_ID_W102', 'LEVEL3_UNIT_ID_W200', 'LEVEL3_UNIT_ID_W201', 'LEVEL3_UNIT_ID_W202', 
    'LEVEL3_UNIT_ID_WA00', 'LEVEL3_UNIT_ID_WA01', 'LEVEL3_UNIT_ID_WA02', 'LEVEL3_UNIT_ID_WA03', 
    'LEVEL3_UNIT_ID_WA04', 'LEVEL3_UNIT_ID_WB00', 'LEVEL3_UNIT_ID_WB01', 'LEVEL3_UNIT_ID_WC00', 
    'LEVEL3_UNIT_ID_WC01', 'LEVEL3_UNIT_ID_WC02', 'LEVEL3_UNIT_ID_WD00', 'LEVEL3_UNIT_ID_WD01', 
    'LEVEL3_UNIT_ID_WD02', 'LEVEL3_UNIT_ID_WE00', 'LEVEL3_UNIT_ID_WE01', 'LEVEL3_UNIT_ID_WF00', 
    'LEVEL3_UNIT_ID_WF01', 'LEVEL3_UNIT_ID_WF02', 'LEVEL3_UNIT_ID_WF03', 'LEVEL3_UNIT_ID_WF04', 
    'LEVEL3_UNIT_ID_WG00', 'LEVEL3_UNIT_ID_WG01', 'LEVEL3_UNIT_ID_WG02', 'LEVEL3_UNIT_ID_WH00', 
    'LEVEL3_UNIT_ID_WH01', 'LEVEL3_UNIT_ID_WH02', 'LEVEL3_UNIT_ID_WH03', 'LEVEL3_UNIT_ID_X000', 
    'LEVEL3_UNIT_ID_X001', 'LEVEL3_UNIT_ID_X0F0', 'LEVEL3_UNIT_ID_Y000', 'LEVEL3_UNIT_ID_Y0D0', 
    'LEVEL3_UNIT_ID_Y0G0', 'LEVEL3_UNIT_ID_Y0J0', 'LEVEL3_UNIT_ID_YCD0', 'LEVEL3_UNIT_ID_YCP0', 
    'LEVEL3_UNIT_ID_YCP1', 'LEVEL3_UNIT_ID_YKD0', 'LEVEL3_UNIT_ID_YKP0', 'LEVEL3_UNIT_ID_Z000', 
    'LEVEL3_UNIT_ID_ZA01', 'LEVEL3_UNIT_ID_ZA02', 'LEVEL3_UNIT_ID_ZA03', 'LEVEL3_UNIT_ID_ZA04', 
    'LEVEL3_UNIT_ID_ZD01', 'LEVEL3_UNIT_ID_ZD02', 'LEVEL3_UNIT_ID_ZE00', 'LEVEL3_UNIT_ID_ZE01', 
    'LEVEL3_UNIT_ID_ZF00', 'LEVEL3_UNIT_ID_ZF01', 'LEVEL3_UNIT_ID_ZH01', 'LEVEL3_UNIT_ID_ZH02', 
    'LEVEL3_UNIT_ID_ZI01', 'LEVEL3_UNIT_ID_ZI02', 'LEVEL3_UNIT_ID_ZK00', 'LEVEL3_UNIT_ID_ZK01', 
    'LEVEL3_UNIT_ID_ZK02', 'LEVEL3_UNIT_ID_ZK03', 'LEVEL3_UNIT_ID_ZK04', 'LEVEL3_UNIT_ID_ZK05', 
    'LEVEL3_UNIT_ID_ZL01', 'LEVEL3_UNIT_ID_ZL02', 'LEVEL3_UNIT_ID_ZL03', 'LEVEL3_UNIT_ID_ZL04', 
    'LEVEL3_UNIT_ID_ZL05', 'LEVEL3_UNIT_ID_ZL06', 'LEVEL3_UNIT_ID_ZL07', 'LEVEL3_UNIT_ID_ZL08', 
    'LEVEL3_UNIT_ID_ZL09', 'LEVEL3_UNIT_ID_ZL10', 'LEVEL3_UNIT_ID_ZL11', 'LEVEL3_UNIT_ID_ZL12', 
    'LEVEL3_UNIT_ID_ZL13', 'LEVEL3_UNIT_ID_ZL14', 'LEVEL3_UNIT_ID_ZL15', 'LEVEL3_UNIT_ID_ZL16', 
    'LEVEL3_UNIT_ID_ZL17', 'LEVEL3_UNIT_ID_ZL18', 'LEVEL3_UNIT_ID_ZL19', 'LEVEL3_UNIT_ID_ZL22', 
    'LEVEL3_UNIT_ID_ZL23', 'LEVEL3_UNIT_ID_ZL24', 'LEVEL3_UNIT_ID_ZL25', 'LEVEL3_UNIT_ID_ZL26', 
    'LEVEL3_UNIT_ID_ZL28', 'LEVEL3_UNIT_ID_ZMF0', 'LEVEL3_UNIT_ID_ZN00', 'LEVEL3_UNIT_ID_ZN01', 
    'LEVEL3_UNIT_ID_ZP00', 'LEVEL3_UNIT_ID_ZP01', 'LEVEL3_UNIT_ID_ZP02', 'LEVEL3_UNIT_ID_ZP03', 
    'LEVEL3_UNIT_ID_ZP05', 'LEVEL3_UNIT_ID_ZQ00', 'LEVEL3_UNIT_ID_ZQ01', 'LEVEL3_UNIT_ID_ZQ02', 
    'LEVEL3_UNIT_ID_ZQ03', 'LEVEL3_UNIT_ID_ZQ04', 'LEVEL3_UNIT_ID_ZQ05', 'LEVEL3_UNIT_ID_ZQ06', 
    'LEVEL3_UNIT_ID_ZQ07', 'LEVEL3_UNIT_ID_ZS00', 'LEVEL3_UNIT_ID_ZS01', 'LEVEL3_UNIT_ID_ZS03', 
    'LEVEL3_UNIT_ID_ZS04', 'LEVEL3_UNIT_ID_ZT00', 'LEVEL3_UNIT_ID_ZT01', 'LEVEL3_UNIT_ID_ZT02', 
    'LEVEL3_UNIT_ID_ZT03', 'LEVEL3_UNIT_ID_ZT04', 'LEVEL3_UNIT_ID_ZT05', 'LEVEL2_UNIT_ID_A000', 
    'LEVEL2_UNIT_ID_AA30', 'LEVEL2_UNIT_ID_B000', 'LEVEL2_UNIT_ID_C000', 'LEVEL2_UNIT_ID_D000', 
    'LEVEL2_UNIT_ID_E000', 'LEVEL2_UNIT_ID_F000', 'LEVEL2_UNIT_ID_G000', 'LEVEL2_UNIT_ID_G100', 
    'LEVEL2_UNIT_ID_G200', 'LEVEL2_UNIT_ID_GB00', 'LEVEL2_UNIT_ID_GC00', 'LEVEL2_UNIT_ID_GD00', 
    'LEVEL2_UNIT_ID_GE00', 'LEVEL2_UNIT_ID_GF00', 'LEVEL2_UNIT_ID_GG00', 'LEVEL2_UNIT_ID_GH00', 
    'LEVEL2_UNIT_ID_GI00', 'LEVEL2_UNIT_ID_H000', 'LEVEL2_UNIT_ID_I000', 'LEVEL2_UNIT_ID_I100', 
    'LEVEL2_UNIT_ID_I200', 'LEVEL2_UNIT_ID_I300', 'LEVEL2_UNIT_ID_J000', 'LEVEL2_UNIT_ID_J100', 
    'LEVEL2_UNIT_ID_K000', 'LEVEL2_UNIT_ID_L000', 'LEVEL2_UNIT_ID_M000', 'LEVEL2_UNIT_ID_N000', 
    'LEVEL2_UNIT_ID_O000', 'LEVEL2_UNIT_ID_P000', 'LEVEL2_UNIT_ID_P200', 'LEVEL2_UNIT_ID_Q000', 
    'LEVEL2_UNIT_ID_QA00', 'LEVEL2_UNIT_ID_QB00', 'LEVEL2_UNIT_ID_QC00', 'LEVEL2_UNIT_ID_QE00', 
    'LEVEL2_UNIT_ID_QF00', 'LEVEL2_UNIT_ID_R000', 'LEVEL2_UNIT_ID_RF00', 'LEVEL2_UNIT_ID_S000', 
    'LEVEL2_UNIT_ID_SA00', 'LEVEL2_UNIT_ID_SB00', 'LEVEL2_UNIT_ID_SC00', 'LEVEL2_UNIT_ID_T000', 
    'LEVEL2_UNIT_ID_U000', 'LEVEL2_UNIT_ID_V000', 'LEVEL2_UNIT_ID_V100', 'LEVEL2_UNIT_ID_V200', 
    'LEVEL2_UNIT_ID_V300', 'LEVEL2_UNIT_ID_V400', 'LEVEL2_UNIT_ID_V500', 'LEVEL2_UNIT_ID_W000', 
    'LEVEL2_UNIT_ID_W100', 'LEVEL2_UNIT_ID_W200', 'LEVEL2_UNIT_ID_WA00', 'LEVEL2_UNIT_ID_WB00', 
    'LEVEL2_UNIT_ID_WC00', 'LEVEL2_UNIT_ID_WD00', 'LEVEL2_UNIT_ID_WE00', 'LEVEL2_UNIT_ID_WF00', 
    'LEVEL2_UNIT_ID_WG00', 'LEVEL2_UNIT_ID_WH00', 'LEVEL2_UNIT_ID_X000', 'LEVEL2_UNIT_ID_Y000', 
    'LEVEL2_UNIT_ID_Z000', 'LEVEL2_UNIT_ID_ZA00', 'LEVEL2_UNIT_ID_ZE00', 'LEVEL2_UNIT_ID_ZK00', 
    'LEVEL2_UNIT_ID_ZN00', 'LEVEL2_UNIT_ID_ZP00', 'LEVEL2_UNIT_ID_ZQ00', 'LEVEL2_UNIT_ID_ZS00', 
    'LEVEL2_UNIT_ID_ZT00', 'LEVEL1_UNIT_ID_AA00', 'LEVEL1_UNIT_ID_G000', 'LEVEL1_UNIT_ID_N000', 
    'LEVEL1_UNIT_ID_Q000', 'LEVEL1_UNIT_ID_R000', 'LEVEL1_UNIT_ID_S000', 'LEVEL1_UNIT_ID_V000', 
    'LEVEL1_UNIT_ID_W000', 'LEVEL1_UNIT_ID_Z000', 'interval_year_y', 'promotion_x', 'promotion_y', 
    'promotion_total', '3year_promotion', '3_5year_promotion', '5up_year_promotion', '3year_promotion_new', 
    '3_5year_promotion_new', '5up_year_promotion_new'])
df_attrition_ped_2_0808


# In[29]:


df_attrition_ped_2_0808['ENTER_DATE'] = pd.to_datetime(df_attrition_ped_2_0808['ENTER_DATE'])
df_attrition_ped_2_0808['ENTER_DATE'] = pd.to_datetime(df_attrition_ped_2_0808['ENTER_DATE'], format='%Y-%m-%d %H:%M')
print(df_attrition_ped_2_0808['ENTER_DATE'].dtype)

df_attrition_ped_2_0808['ENTER_DATE'] = pd.to_datetime(df_attrition_ped_2_0808['ENTER_DATE'], errors='coerce')
df_attrition_ped_2_0808.dropna(subset=['ENTER_DATE'], inplace=True) 

df_attrition_ped_2_0808['ENTER_DATE_year'] = df_attrition_ped_2_0808['ENTER_DATE'].dt.year
df_attrition_ped_2_0808['ENTER_DATE_month'] = df_attrition_ped_2_0808['ENTER_DATE'].dt.month
df_attrition_ped_2_0808['ENTER_DATE_day'] = df_attrition_ped_2_0808['ENTER_DATE'].dt.day
#
df_attrition_ped_2_0808['START_DATE'] = pd.to_datetime(df_attrition_ped_2_0808['START_DATE'])
df_attrition_ped_2_0808['START_DATE'] = pd.to_datetime(df_attrition_ped_2_0808['START_DATE'], format='%Y-%m-%d %H:%M')
print(df_attrition_ped_2_0808['START_DATE'].dtype)

df_attrition_ped_2_0808['START_DATE'] = pd.to_datetime(df_attrition_ped_2_0808['START_DATE'], errors='coerce')
df_attrition_ped_2_0808.dropna(subset=['START_DATE'], inplace=True) 

df_attrition_ped_2_0808['START_DATE_year'] = df_attrition_ped_2_0808['START_DATE'].dt.year
df_attrition_ped_2_0808['START_DATE_month'] = df_attrition_ped_2_0808['START_DATE'].dt.month
df_attrition_ped_2_0808['START_DATE_day'] = df_attrition_ped_2_0808['START_DATE'].dt.day
#
print(df_attrition_ped_2_0808['END_DATE'].dtype)
df_attrition_ped_2_0808['END_DATE'] = df_attrition_ped_2_0808['END_DATE'].astype(str)

df_attrition_ped_2_0808['END_DATE_YEAR'] = df_attrition_ped_2_0808['END_DATE'].str[:4].astype(int)
df_attrition_ped_2_0808['END_DATE_MONTH'] = df_attrition_ped_2_0808['END_DATE'].str[5:7].astype(int)
df_attrition_ped_2_0808['END_DATE_DATE'] = df_attrition_ped_2_0808['END_DATE'].str[8:10].astype(int)

#
df_attrition_ped_2_0808['TITLE_DATE'] = pd.to_datetime(df_attrition_ped_2_0808['TITLE_DATE'])
df_attrition_ped_2_0808['TITLE_DATE'] = pd.to_datetime(df_attrition_ped_2_0808['TITLE_DATE'], format='%Y-%m-%d %H:%M')
print(df_attrition_ped_2_0807['TITLE_DATE'].dtype)

df_attrition_ped_2_0808['TITLE_DATE'] = pd.to_datetime(df_attrition_ped_2_0808['TITLE_DATE'], errors='coerce')
df_attrition_ped_2_0808.dropna(subset=['TITLE_DATE'], inplace=True) 

df_attrition_ped_2_0808['TITLE_DATE_year'] = df_attrition_ped_2_0808['TITLE_DATE'].dt.year
df_attrition_ped_2_0808['TITLE_DATE_month'] = df_attrition_ped_2_0808['TITLE_DATE'].dt.month
df_attrition_ped_2_0808['TITLE_DATE_day'] = df_attrition_ped_2_0808['TITLE_DATE'].dt.day


df_attrition_ped_2_0807


# In[30]:


print("EMP_STATUS 数据类型:", df_attrition_ped_2_0808['EMP_STATUS'].dtype)
#df_attrition_ped_2_0807['EMP_STATUS'], unique = pd.factorize(df_attrition_ped_2_0807['EMP_STATUS'])
df_attrition_ped_2_0808['EMP_STATUS']=df_attrition_ped_2_0808['EMP_STATUS'].astype(int)
df_attrition_ped_2_0808['attraction'] = 0  # 默认值为 0

# 当 EMP_STAUTS 等于 4 时，将 'attraction' 设置为 1
df_attrition_ped_2_0808.loc[df_attrition_ped_2_0808['EMP_STATUS'] == 4, 'attraction'] = 1
df_attrition_ped_2_0808


# In[31]:


print(df_attrition_ped_2_0808.columns)


# In[32]:


# 創建新的 DataFrame，只使用實際存在的列
df_attrition_ped_data = df_attrition_ped_2_2001.loc[:, ~df_attrition_ped_2_2001.columns.duplicated()][existing_columns]

# 如果需要，可以再次重置索引
df_attrition_ped_data = df_attrition_ped_2_0808.reset_index(drop=True)


#df_attrition_ped_data.to_csv('df_attrition_ped_data.csv', encoding='utf-8')
print(df_attrition_ped_data)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[33]:


#!pip install lightgbm --config-settings=cmake.define.USE_GPU=ON --proxy=http://172.17.5.199:8080
#!pip install beautifulsoup --proxy=http://172.17.5.199:8080


engine = create_engine("mysql+mysqlconnector://root:Tdc202106@172.17.11.76:3306/EC")
connection = engine.connect()
leave = connection.execute("select * from EC.psdabsn")

df_leave = pd.DataFrame(leave)


# In[34]:


df_leave = pd.DataFrame(df_leave,columns=['EMP_NO', 'ABSN_BDATE', 'ABSN_EDATE', 'ABSN_NO',
       'ABSN_DAY', 'ABSN_HR'])
print(df_leave['ABSN_DAY'].dtype)
df_leave['ABSN_DAY'] = pd.to_numeric(df_leave['ABSN_DAY'], errors='coerce')

# 2. 將 NaN 值填充為 1 (或者你認為合適的其他值)
df_leave['ABSN_DAY'] = df_leave['ABSN_DAY'].fillna(1)

# 3. 將值轉換為整數
df_leave['ABSN_DAY'] = df_leave['ABSN_DAY'].astype(int)

# 4. 將 0 值變成 1 (如果你仍然需要這個操作的話)
df_leave['ABSN_DAY'] = np.where(df_leave['ABSN_DAY'] == 0, 1, df_leave['ABSN_DAY'])


df_leave['ABSN_BDATE'] = pd.to_datetime(df_leave['ABSN_BDATE'], format='%Y-%m-%d')
df_leave['ABSN_EDATE'] = pd.to_datetime(df_leave['ABSN_EDATE'], format='%Y-%m-%d')


df_leave['ABSN_BDATE_YEAR'] = df_leave['ABSN_BDATE'].dt.year
df_leave['ABSN_BDATE_MONTH'] = df_leave['ABSN_BDATE'].dt.month
df_leave['ABSN_BDATE_DAY'] = df_leave['ABSN_BDATE'].dt.day


df_leave['ABSN_EDATE_YEAR'] = df_leave['ABSN_EDATE'].dt.year
df_leave['ABSN_EDATE_MONTH'] = df_leave['ABSN_EDATE'].dt.month
df_leave['ABSN_EDATE_DAY'] = df_leave['ABSN_EDATE'].dt.day

#df_leave.to_csv('df_leave.csv',encoding='utf8')



# In[35]:


df_leave['ABSN_NO'] = df_leave['ABSN_NO'].astype(str)

# 篩選出 ABSN_NO 為 03、05 或 09 的行
filtered_df_all = df_leave[df_leave['ABSN_NO'].isin(['03', '05', '09', '07' ,'11', '12','18','10','17','16','06','04','02','01'])]


# In[36]:


filtered_df_all['ABSN_BDATE'] = pd.to_datetime(filtered_df_all['ABSN_BDATE'])
#filtered_df_all['ABSN_BDATE_YEAR'] = pd.to_datetime(filtered_df_all['ABSN_BDATE_YEAR'])

# 創建新的 YYYY/MM 欄位
#filtered_df_all['ABSN_BDATE_YEAR'] = filtered_df_all['ABSN_BDATE'].dt.strftime('%Y')
filtered_df_all['YYYY-NO'] = filtered_df_all['ABSN_BDATE_YEAR'].astype(str) + '-' + filtered_df_all['ABSN_NO'].astype(str)


# 按員工和月份分組，然後計算請假天數總和
df_leave = filtered_df_all.groupby(['EMP_NO','YYYY-NO'])['ABSN_DAY'].sum().reset_index()


# In[37]:


filtered_df_all['ABSN_BDATE'] = pd.to_datetime(filtered_df_all['ABSN_BDATE'])
#filtered_df_all['ABSN_BDATE_YEAR'] = pd.to_datetime(filtered_df_all['ABSN_BDATE_YEAR'])

# 創建新的 YYYY/MM 欄位
#filtered_df_all['ABSN_BDATE_YEAR'] = filtered_df_all['ABSN_BDATE'].dt.strftime('%Y')
filtered_df_all['YYYY-NO'] = filtered_df_all['ABSN_BDATE_YEAR'].astype(str) + '-' + filtered_df_all['ABSN_NO'].astype(str)


# 按員工和月份分組，然後計算請假天數總和
df_leave = filtered_df_all.groupby(['EMP_NO','YYYY-NO'])['ABSN_DAY'].sum().reset_index()


# In[38]:


df_leave = df_leave.rename(columns={'全台員編_請假': 'EMP_NO'})
df_leave = df_leave.rename(columns={'全台員工姓名_請假': 'EMP_NAME'})
df_leave


# In[39]:


print(df_leave.columns)


# In[40]:


df_attrition_ped_2_0808['EMP_NO'] = pd.to_numeric(df_attrition_ped_2_0808['EMP_NO'], errors='coerce')
df_leave['EMP_NO'] = pd.to_numeric(df_leave['EMP_NO'], errors='coerce')


df_attrition_ped_3 = pd.merge(df_attrition_ped_2_0808, df_leave, 
                              on='EMP_NO', 
                              how='left')
#df_attrition_ped_3.to_csv('df_attrition_ped_3.csv',encoding='utf8')

df_attrition_ped_3


# In[41]:


list(df_attrition_ped_3.columns)


# In[42]:


print (df_attrition_ped_3.columns.to_list())


# In[43]:


df_attrition_ped_3 = pd.DataFrame(df_attrition_ped_3,columns=['EMP_NO', 'EMP_NAME', 'BIRTH_DATE', 'ID_NO',
'SEX_FLAG', 'ENTER_DATE', 'BEGIN_DATE', 'PROVINCE','CITY', 'BIRTH_ZIP', 'BIRTH_ADDR', 'COM_ZIP',
'START_DATE', 'SEQ_NO', 'PREVIOUS_SEQ_NO', 'NEXT_SEQ_NO', 'END_DATE', 'CHANGE_TYPE', 'EMP_TYPE', 'EDUCATION', 'DEPT_ID',
'STORE_NO', 'TITLE_ID', 'TITLE_DATE', 'FUNC_ID', 'FUNC_DATE','JOBGRADE_ID', 'JOBLEVEL_ID', 'GRADE_DATE', 'CHANGE_NO',
'UPD_TIME', 'UNIT_TYPE', 'DEPT_LEVEL', 'EXIST_FLAG','IS_DC_CENTER', 'LEVEL2_IS_DC_CENTER', 'ACTUAL_PARENT_UNIT_ID',
'SLRY_UNIT_ID', 'age', 'interval', 'interval_year_x', 'UNIT_ID_A000','UNIT_ID_A001', 'UNIT_ID_A0B0', 'UNIT_ID_A0C0', 'UNIT_ID_A0M0',
'UNIT_ID_A0T0', 'UNIT_ID_AA30', 'UNIT_ID_AA31', 'UNIT_ID_AA32','UNIT_ID_B0P0', 'UNIT_ID_C000', 'UNIT_ID_C001', 'UNIT_ID_C002', 
'UNIT_ID_C003', 'UNIT_ID_C004', 'UNIT_ID_D000', 'UNIT_ID_D0D1','UNIT_ID_D0D2', 'UNIT_ID_D0G0', 'UNIT_ID_D0J0', 'UNIT_ID_DBP0', 
'UNIT_ID_DCD0', 'UNIT_ID_DCP0', 'UNIT_ID_DFD0', 'UNIT_ID_DFP0','UNIT_ID_DHD0', 'UNIT_ID_DHG0', 'UNIT_ID_DHP0', 'UNIT_ID_DKD0', 
'UNIT_ID_DKP0', 'UNIT_ID_DKP1', 'UNIT_ID_E000', 'UNIT_ID_E0G0','UNIT_ID_E0H0', 'UNIT_ID_E0I0', 'UNIT_ID_E0J0', 'UNIT_ID_E0P0', 
'UNIT_ID_E0Q0', 'UNIT_ID_E0R0', 'UNIT_ID_F000', 'UNIT_ID_F0A0','UNIT_ID_F0F0', 'UNIT_ID_F0T0', 'UNIT_ID_G000', 'UNIT_ID_G100', 
'UNIT_ID_G101', 'UNIT_ID_G102', 'UNIT_ID_G103', 'UNIT_ID_G104','UNIT_ID_G105', 'UNIT_ID_G106', 'UNIT_ID_G200', 'UNIT_ID_G201', 
'UNIT_ID_G202', 'UNIT_ID_G203', 'UNIT_ID_GA01', 'UNIT_ID_GA02','UNIT_ID_GA03', 'UNIT_ID_GB00', 'UNIT_ID_GB01', 'UNIT_ID_GC00', 
'UNIT_ID_GC01', 'UNIT_ID_GC02', 'UNIT_ID_GC03', 'UNIT_ID_GD00','UNIT_ID_GD01', 'UNIT_ID_GD02', 'UNIT_ID_GE01', 'UNIT_ID_GE02', 
'UNIT_ID_GE03', 'UNIT_ID_GF00', 'UNIT_ID_GF01', 'UNIT_ID_GF02','UNIT_ID_GG00', 'UNIT_ID_GG01', 'UNIT_ID_GH00', 'UNIT_ID_GH01', 
'UNIT_ID_GH02', 'UNIT_ID_GI00', 'UNIT_ID_GI01', 'UNIT_ID_GI02','UNIT_ID_GI03', 'UNIT_ID_GI04', 'UNIT_ID_H000', 'UNIT_ID_H0G0', 
'UNIT_ID_H0J0', 'UNIT_ID_HCD0', 'UNIT_ID_HCP0', 'UNIT_ID_I000','UNIT_ID_I0E0', 'UNIT_ID_I0P0', 'UNIT_ID_I0S0', 'UNIT_ID_I100', 
'UNIT_ID_I101', 'UNIT_ID_I102', 'UNIT_ID_I103', 'UNIT_ID_I104','UNIT_ID_I105', 'UNIT_ID_I106', 'UNIT_ID_I200', 'UNIT_ID_I201', 
'UNIT_ID_I202', 'UNIT_ID_I301', 'UNIT_ID_I302', 'UNIT_ID_J000','UNIT_ID_J0J0', 'UNIT_ID_J100', 'UNIT_ID_J101', 'UNIT_ID_J102', 
'UNIT_ID_J103', 'UNIT_ID_J104', 'UNIT_ID_K000', 'UNIT_ID_K0G0','UNIT_ID_K0J0', 'UNIT_ID_KCD1', 'UNIT_ID_KCD2', 'UNIT_ID_KCD3', 
'UNIT_ID_KCP1', 'UNIT_ID_KKD0', 'UNIT_ID_KKP0', 'UNIT_ID_L000','UNIT_ID_L0D1', 'UNIT_ID_L0D2', 'UNIT_ID_L0D3', 'UNIT_ID_L0G0', 
'UNIT_ID_L0J0', 'UNIT_ID_L0P0', 'UNIT_ID_L0P3', 'UNIT_ID_LCD0','UNIT_ID_LCP0', 'UNIT_ID_LFD0', 'UNIT_ID_LFP0', 'UNIT_ID_LKD0', 
'UNIT_ID_LKP0', 'UNIT_ID_LWD1', 'UNIT_ID_M000', 'UNIT_ID_M0A0','UNIT_ID_M0F0', 'UNIT_ID_M0H0', 'UNIT_ID_N000', 'UNIT_ID_O000', 
'UNIT_ID_O0F0', 'UNIT_ID_O0M0', 'UNIT_ID_P000', 'UNIT_ID_P0P0','UNIT_ID_P0T0', 'UNIT_ID_P101', 'UNIT_ID_P102', 'UNIT_ID_P200', 
'UNIT_ID_P201', 'UNIT_ID_P202', 'UNIT_ID_P203', 'UNIT_ID_Q000','UNIT_ID_QA00', 'UNIT_ID_QA01', 'UNIT_ID_QA02', 'UNIT_ID_QA03', 
'UNIT_ID_QB00', 'UNIT_ID_QB01', 'UNIT_ID_QB02', 'UNIT_ID_QC00','UNIT_ID_QC01', 'UNIT_ID_QC02', 'UNIT_ID_QC03', 'UNIT_ID_QD01', 
'UNIT_ID_QD02', 'UNIT_ID_QD03', 'UNIT_ID_QD04', 'UNIT_ID_QD05','UNIT_ID_QD06', 'UNIT_ID_QD07', 'UNIT_ID_QD08', 'UNIT_ID_QE00', 
'UNIT_ID_QE01', 'UNIT_ID_QE02', 'UNIT_ID_QE03', 'UNIT_ID_QE04','UNIT_ID_QE05', 'UNIT_ID_QE06', 'UNIT_ID_QE07', 'UNIT_ID_QE08', 
'UNIT_ID_QE09', 'UNIT_ID_QF00', 'UNIT_ID_QF01', 'UNIT_ID_QF02','UNIT_ID_QF03', 'UNIT_ID_QF04', 'UNIT_ID_QF06', 'UNIT_ID_QF07', 
'UNIT_ID_QK01', 'UNIT_ID_QK02', 'UNIT_ID_QK03', 'UNIT_ID_QK04','UNIT_ID_QK05', 'UNIT_ID_QK06', 'UNIT_ID_QK07', 'UNIT_ID_QL01', 
'UNIT_ID_QL02', 'UNIT_ID_QL04', 'UNIT_ID_QL05', 'UNIT_ID_QL06','UNIT_ID_QL07', 'UNIT_ID_QT01', 'UNIT_ID_QT02', 'UNIT_ID_QT03', 
'UNIT_ID_QT04', 'UNIT_ID_QU01', 'UNIT_ID_QU02', 'UNIT_ID_QU03','UNIT_ID_QU04', 'UNIT_ID_QU05', 'UNIT_ID_QU06', 'UNIT_ID_QU07', 
'UNIT_ID_QU08', 'UNIT_ID_QY01', 'UNIT_ID_QY02', 'UNIT_ID_QY03','UNIT_ID_QY04', 'UNIT_ID_R000', 'UNIT_ID_RF00', 'UNIT_ID_RF01', 
'UNIT_ID_S000', 'UNIT_ID_SA00', 'UNIT_ID_SA01', 'UNIT_ID_SB00','UNIT_ID_SB01', 'UNIT_ID_SC00', 'UNIT_ID_SC01', 'UNIT_ID_SC02', 
'UNIT_ID_T000', 'UNIT_ID_T0G0', 'UNIT_ID_T0J0', 'UNIT_ID_TCD1','UNIT_ID_TCD2', 'UNIT_ID_TCD3', 'UNIT_ID_TCP1', 'UNIT_ID_TKD0', 
'UNIT_ID_TKP0', 'UNIT_ID_U000', 'UNIT_ID_U0D0', 'UNIT_ID_U0G0','UNIT_ID_U0J0', 'UNIT_ID_UCD0', 'UNIT_ID_UCP0', 'UNIT_ID_UCP1', 
'UNIT_ID_UCP2', 'UNIT_ID_UCP3', 'UNIT_ID_UCP4', 'UNIT_ID_UCP5','UNIT_ID_UCP6', 'UNIT_ID_UCP7', 'UNIT_ID_UCP8', 'UNIT_ID_V000', 
'UNIT_ID_V100', 'UNIT_ID_V101', 'UNIT_ID_V102', 'UNIT_ID_V103','UNIT_ID_V104', 'UNIT_ID_V105', 'UNIT_ID_V106', 'UNIT_ID_V200', 
'UNIT_ID_V201', 'UNIT_ID_V300', 'UNIT_ID_V301', 'UNIT_ID_V401','UNIT_ID_V402', 'UNIT_ID_V403', 'UNIT_ID_V404', 'UNIT_ID_V500', 
'UNIT_ID_V501', 'UNIT_ID_V502', 'UNIT_ID_W000', 'UNIT_ID_W100','UNIT_ID_W101', 'UNIT_ID_W102', 'UNIT_ID_W200', 'UNIT_ID_W201', 
'UNIT_ID_W202', 'UNIT_ID_WA00', 'UNIT_ID_WA01', 'UNIT_ID_WA02','UNIT_ID_WA03', 'UNIT_ID_WA04', 'UNIT_ID_WB00', 'UNIT_ID_WB01', 
'UNIT_ID_WC00', 'UNIT_ID_WC01', 'UNIT_ID_WC02', 'UNIT_ID_WD00','UNIT_ID_WD01', 'UNIT_ID_WD02', 'UNIT_ID_WE00', 'UNIT_ID_WE01', 
'UNIT_ID_WF00', 'UNIT_ID_WF01', 'UNIT_ID_WF02', 'UNIT_ID_WF03','UNIT_ID_WF04', 'UNIT_ID_WG00', 'UNIT_ID_WG01', 'UNIT_ID_WG02', 
'UNIT_ID_WH00', 'UNIT_ID_WH01', 'UNIT_ID_WH02', 'UNIT_ID_WH03','UNIT_ID_X000', 'UNIT_ID_X001', 'UNIT_ID_X0F0', 'UNIT_ID_Y000', 
'UNIT_ID_Y0D0', 'UNIT_ID_Y0G0', 'UNIT_ID_Y0J0', 'UNIT_ID_YCD0','UNIT_ID_YCP0', 'UNIT_ID_YCP1', 'UNIT_ID_YKD0', 'UNIT_ID_YKP0', 
'UNIT_ID_Z000', 'UNIT_ID_ZA01', 'UNIT_ID_ZA02', 'UNIT_ID_ZA03','UNIT_ID_ZA04', 'UNIT_ID_ZD01', 'UNIT_ID_ZD02', 'UNIT_ID_ZE00', 
'UNIT_ID_ZE01', 'UNIT_ID_ZF00', 'UNIT_ID_ZF01', 'UNIT_ID_ZH01','UNIT_ID_ZH02', 'UNIT_ID_ZI01', 'UNIT_ID_ZI02', 'UNIT_ID_ZK00', 
'UNIT_ID_ZK01', 'UNIT_ID_ZK02', 'UNIT_ID_ZK03', 'UNIT_ID_ZK04','UNIT_ID_ZK05', 'UNIT_ID_ZL01', 'UNIT_ID_ZL02', 'UNIT_ID_ZL03', 
'UNIT_ID_ZL04', 'UNIT_ID_ZL05', 'UNIT_ID_ZL06', 'UNIT_ID_ZL07','UNIT_ID_ZL08', 'UNIT_ID_ZL09', 'UNIT_ID_ZL10', 'UNIT_ID_ZL11', 
'UNIT_ID_ZL12', 'UNIT_ID_ZL13', 'UNIT_ID_ZL14', 'UNIT_ID_ZL15','UNIT_ID_ZL16', 'UNIT_ID_ZL17', 'UNIT_ID_ZL18', 'UNIT_ID_ZL19', 
'UNIT_ID_ZL22', 'UNIT_ID_ZL23', 'UNIT_ID_ZL24', 'UNIT_ID_ZL25','UNIT_ID_ZL26', 'UNIT_ID_ZL28', 'UNIT_ID_ZMF0', 'UNIT_ID_ZN00', 
'UNIT_ID_ZN01', 'UNIT_ID_ZP00', 'UNIT_ID_ZP01', 'UNIT_ID_ZP02','UNIT_ID_ZP03', 'UNIT_ID_ZP05', 'UNIT_ID_ZQ00', 'UNIT_ID_ZQ01', 
'UNIT_ID_ZQ02', 'UNIT_ID_ZQ03', 'UNIT_ID_ZQ04', 'UNIT_ID_ZQ05','UNIT_ID_ZQ06', 'UNIT_ID_ZQ07', 'UNIT_ID_ZS00', 'UNIT_ID_ZS01', 
'UNIT_ID_ZS03', 'UNIT_ID_ZS04', 'UNIT_ID_ZT00', 'UNIT_ID_ZT01','UNIT_ID_ZT02', 'UNIT_ID_ZT03', 'UNIT_ID_ZT04', 'UNIT_ID_ZT05', 
'PARENT_UNIT_ID_A000', 'PARENT_UNIT_ID_AA30', 'PARENT_UNIT_ID_B000','PARENT_UNIT_ID_C000', 'PARENT_UNIT_ID_D000', 'PARENT_UNIT_ID_E000', 
'PARENT_UNIT_ID_F000', 'PARENT_UNIT_ID_G000', 'PARENT_UNIT_ID_G100','PARENT_UNIT_ID_G200', 'PARENT_UNIT_ID_GB00', 'PARENT_UNIT_ID_GC00', 
'PARENT_UNIT_ID_GD00', 'PARENT_UNIT_ID_GE00', 'PARENT_UNIT_ID_GF00','PARENT_UNIT_ID_GG00', 'PARENT_UNIT_ID_GH00', 'PARENT_UNIT_ID_GI00', 
'PARENT_UNIT_ID_H000', 'PARENT_UNIT_ID_I000', 'PARENT_UNIT_ID_I100','PARENT_UNIT_ID_I200', 'PARENT_UNIT_ID_I300', 'PARENT_UNIT_ID_J000', 
'PARENT_UNIT_ID_J100', 'PARENT_UNIT_ID_K000', 'PARENT_UNIT_ID_L000','PARENT_UNIT_ID_M000', 'PARENT_UNIT_ID_N000', 'PARENT_UNIT_ID_O000', 
'PARENT_UNIT_ID_P000', 'PARENT_UNIT_ID_P200', 'PARENT_UNIT_ID_Q000','PARENT_UNIT_ID_QA00', 'PARENT_UNIT_ID_QB00', 'PARENT_UNIT_ID_QC00', 
'PARENT_UNIT_ID_QE00', 'PARENT_UNIT_ID_QF00', 'PARENT_UNIT_ID_R000','PARENT_UNIT_ID_RF00', 'PARENT_UNIT_ID_S000', 'PARENT_UNIT_ID_SA00', 
'PARENT_UNIT_ID_SB00', 'PARENT_UNIT_ID_SC00', 'PARENT_UNIT_ID_T000','PARENT_UNIT_ID_U000', 'PARENT_UNIT_ID_V000', 'PARENT_UNIT_ID_V100', 
'PARENT_UNIT_ID_V200', 'PARENT_UNIT_ID_V300', 'PARENT_UNIT_ID_V400','PARENT_UNIT_ID_V500', 'PARENT_UNIT_ID_W000', 'PARENT_UNIT_ID_W100', 
'PARENT_UNIT_ID_W200', 'PARENT_UNIT_ID_WA00', 'PARENT_UNIT_ID_WB00','PARENT_UNIT_ID_WC00', 'PARENT_UNIT_ID_WD00', 'PARENT_UNIT_ID_WE00', 
'PARENT_UNIT_ID_WF00', 'PARENT_UNIT_ID_WG00', 'PARENT_UNIT_ID_WH00','PARENT_UNIT_ID_X000', 'PARENT_UNIT_ID_Y000', 'PARENT_UNIT_ID_Z000', 
'PARENT_UNIT_ID_ZA00', 'PARENT_UNIT_ID_ZE00', 'PARENT_UNIT_ID_ZK00','PARENT_UNIT_ID_ZN00', 'PARENT_UNIT_ID_ZP00', 'PARENT_UNIT_ID_ZQ00', 
'PARENT_UNIT_ID_ZS00', 'PARENT_UNIT_ID_ZT00', 'LEVEL3_UNIT_ID_A000','LEVEL3_UNIT_ID_A001', 'LEVEL3_UNIT_ID_A0B0', 'LEVEL3_UNIT_ID_A0C0',
'LEVEL3_UNIT_ID_A0M0', 'LEVEL3_UNIT_ID_A0T0', 'LEVEL3_UNIT_ID_AA30','LEVEL3_UNIT_ID_AA31', 'LEVEL3_UNIT_ID_AA32', 'LEVEL3_UNIT_ID_B0P0', 
'LEVEL3_UNIT_ID_C000', 'LEVEL3_UNIT_ID_C001', 'LEVEL3_UNIT_ID_C002','LEVEL3_UNIT_ID_C003', 'LEVEL3_UNIT_ID_C004', 'LEVEL3_UNIT_ID_D000', 
'LEVEL3_UNIT_ID_D0D1', 'LEVEL3_UNIT_ID_D0D2', 'LEVEL3_UNIT_ID_D0G0','LEVEL3_UNIT_ID_D0J0', 'LEVEL3_UNIT_ID_DBP0', 'LEVEL3_UNIT_ID_DCD0', 
'LEVEL3_UNIT_ID_DCP0', 'LEVEL3_UNIT_ID_DFD0', 'LEVEL3_UNIT_ID_DFP0','LEVEL3_UNIT_ID_DHD0', 'LEVEL3_UNIT_ID_DHG0', 'LEVEL3_UNIT_ID_DHP0', 
'LEVEL3_UNIT_ID_DKD0', 'LEVEL3_UNIT_ID_DKP0', 'LEVEL3_UNIT_ID_DKP1','LEVEL3_UNIT_ID_E000', 'LEVEL3_UNIT_ID_E0G0', 'LEVEL3_UNIT_ID_E0H0', 
'LEVEL3_UNIT_ID_E0I0', 'LEVEL3_UNIT_ID_E0J0', 'LEVEL3_UNIT_ID_E0P0','LEVEL3_UNIT_ID_E0Q0', 'LEVEL3_UNIT_ID_E0R0', 'LEVEL3_UNIT_ID_F000', 
'LEVEL3_UNIT_ID_F0A0', 'LEVEL3_UNIT_ID_F0F0', 'LEVEL3_UNIT_ID_F0T0','LEVEL3_UNIT_ID_G000', 'LEVEL3_UNIT_ID_G100', 'LEVEL3_UNIT_ID_G101', 
'LEVEL3_UNIT_ID_G102', 'LEVEL3_UNIT_ID_G103', 'LEVEL3_UNIT_ID_G104','LEVEL3_UNIT_ID_G105', 'LEVEL3_UNIT_ID_G106', 'LEVEL3_UNIT_ID_G200', 
'LEVEL3_UNIT_ID_G201', 'LEVEL3_UNIT_ID_G202', 'LEVEL3_UNIT_ID_G203','LEVEL3_UNIT_ID_GA01', 'LEVEL3_UNIT_ID_GA02', 'LEVEL3_UNIT_ID_GA03', 
'LEVEL3_UNIT_ID_GB00', 'LEVEL3_UNIT_ID_GB01', 'LEVEL3_UNIT_ID_GC00','LEVEL3_UNIT_ID_GC01', 'LEVEL3_UNIT_ID_GC02', 'LEVEL3_UNIT_ID_GC03', 
'LEVEL3_UNIT_ID_GD00', 'LEVEL3_UNIT_ID_GD01', 'LEVEL3_UNIT_ID_GD02', 'LEVEL3_UNIT_ID_GE01', 'LEVEL3_UNIT_ID_GE02', 'LEVEL3_UNIT_ID_GE03', 
'LEVEL3_UNIT_ID_GF00', 'LEVEL3_UNIT_ID_GF01', 'LEVEL3_UNIT_ID_GF02', 'LEVEL3_UNIT_ID_GG00', 'LEVEL3_UNIT_ID_GG01', 'LEVEL3_UNIT_ID_GH00', 
'LEVEL3_UNIT_ID_GH01', 'LEVEL3_UNIT_ID_GH02', 'LEVEL3_UNIT_ID_GI00', 'LEVEL3_UNIT_ID_GI01', 'LEVEL3_UNIT_ID_GI02', 'LEVEL3_UNIT_ID_GI03', 
'LEVEL3_UNIT_ID_GI04', 'LEVEL3_UNIT_ID_H000', 'LEVEL3_UNIT_ID_H0G0', 'LEVEL3_UNIT_ID_H0J0', 'LEVEL3_UNIT_ID_HCD0', 'LEVEL3_UNIT_ID_HCP0', 
'LEVEL3_UNIT_ID_I000', 'LEVEL3_UNIT_ID_I0E0', 'LEVEL3_UNIT_ID_I0P0', 'LEVEL3_UNIT_ID_I0S0', 'LEVEL3_UNIT_ID_I100', 'LEVEL3_UNIT_ID_I101', 
'LEVEL3_UNIT_ID_I102', 'LEVEL3_UNIT_ID_I103', 'LEVEL3_UNIT_ID_I104', 'LEVEL3_UNIT_ID_I105', 'LEVEL3_UNIT_ID_I106', 'LEVEL3_UNIT_ID_I200', 
'LEVEL3_UNIT_ID_I201', 'LEVEL3_UNIT_ID_I202', 'LEVEL3_UNIT_ID_I301', 'LEVEL3_UNIT_ID_I302', 'LEVEL3_UNIT_ID_J000', 'LEVEL3_UNIT_ID_J0J0', 
'LEVEL3_UNIT_ID_J100', 'LEVEL3_UNIT_ID_J101', 'LEVEL3_UNIT_ID_J102', 'LEVEL3_UNIT_ID_J103', 'LEVEL3_UNIT_ID_J104', 'LEVEL3_UNIT_ID_K000', 
'LEVEL3_UNIT_ID_K0G0', 'LEVEL3_UNIT_ID_K0J0', 'LEVEL3_UNIT_ID_KCD1', 'LEVEL3_UNIT_ID_KCD2', 'LEVEL3_UNIT_ID_KCD3', 'LEVEL3_UNIT_ID_KCP1', 
'LEVEL3_UNIT_ID_KKD0', 'LEVEL3_UNIT_ID_KKP0', 'LEVEL3_UNIT_ID_L000', 'LEVEL3_UNIT_ID_L0D1', 'LEVEL3_UNIT_ID_L0D2', 'LEVEL3_UNIT_ID_L0D3', 
'LEVEL3_UNIT_ID_L0G0', 'LEVEL3_UNIT_ID_L0J0', 'LEVEL3_UNIT_ID_L0P0', 'LEVEL3_UNIT_ID_L0P3', 'LEVEL3_UNIT_ID_LCD0', 'LEVEL3_UNIT_ID_LCP0', 
'LEVEL3_UNIT_ID_LFD0', 'LEVEL3_UNIT_ID_LFP0', 'LEVEL3_UNIT_ID_LKD0','LEVEL3_UNIT_ID_LKP0', 'LEVEL3_UNIT_ID_LWD1', 'LEVEL3_UNIT_ID_M000', 
'LEVEL3_UNIT_ID_M0A0', 'LEVEL3_UNIT_ID_M0F0', 'LEVEL3_UNIT_ID_M0H0','LEVEL3_UNIT_ID_N000', 'LEVEL3_UNIT_ID_O000', 'LEVEL3_UNIT_ID_O0F0', 
'LEVEL3_UNIT_ID_O0M0', 'LEVEL3_UNIT_ID_P000', 'LEVEL3_UNIT_ID_P0P0','LEVEL3_UNIT_ID_P0T0', 'LEVEL3_UNIT_ID_P101', 'LEVEL3_UNIT_ID_P102', 
'LEVEL3_UNIT_ID_P200', 'LEVEL3_UNIT_ID_P201', 'LEVEL3_UNIT_ID_P202','LEVEL3_UNIT_ID_P203', 'LEVEL3_UNIT_ID_Q000', 'LEVEL3_UNIT_ID_QA00', 
'LEVEL3_UNIT_ID_QA01', 'LEVEL3_UNIT_ID_QA02', 'LEVEL3_UNIT_ID_QA03','LEVEL3_UNIT_ID_QB00', 'LEVEL3_UNIT_ID_QB01', 'LEVEL3_UNIT_ID_QB02', 
'LEVEL3_UNIT_ID_QC00', 'LEVEL3_UNIT_ID_QC01', 'LEVEL3_UNIT_ID_QC02','LEVEL3_UNIT_ID_QC03', 'LEVEL3_UNIT_ID_QD01', 'LEVEL3_UNIT_ID_QD02', 
'LEVEL3_UNIT_ID_QD03', 'LEVEL3_UNIT_ID_QD04', 'LEVEL3_UNIT_ID_QD05','LEVEL3_UNIT_ID_QD06', 'LEVEL3_UNIT_ID_QD07', 'LEVEL3_UNIT_ID_QD08', 
'LEVEL3_UNIT_ID_QE00', 'LEVEL3_UNIT_ID_QE01', 'LEVEL3_UNIT_ID_QE02','LEVEL3_UNIT_ID_QE03', 'LEVEL3_UNIT_ID_QE04', 'LEVEL3_UNIT_ID_QE05', 
'LEVEL3_UNIT_ID_QE06', 'LEVEL3_UNIT_ID_QE07', 'LEVEL3_UNIT_ID_QE08','LEVEL3_UNIT_ID_QE09', 'LEVEL3_UNIT_ID_QF00', 'LEVEL3_UNIT_ID_QF01', 
'LEVEL3_UNIT_ID_QF02', 'LEVEL3_UNIT_ID_QF03', 'LEVEL3_UNIT_ID_QF04','LEVEL3_UNIT_ID_QF06', 'LEVEL3_UNIT_ID_QF07', 'LEVEL3_UNIT_ID_QK01', 
'LEVEL3_UNIT_ID_QK02', 'LEVEL3_UNIT_ID_QK03', 'LEVEL3_UNIT_ID_QK04','LEVEL3_UNIT_ID_QK05', 'LEVEL3_UNIT_ID_QK06', 'LEVEL3_UNIT_ID_QK07', 
'LEVEL3_UNIT_ID_QL01', 'LEVEL3_UNIT_ID_QL02', 'LEVEL3_UNIT_ID_QL04','LEVEL3_UNIT_ID_QL05', 'LEVEL3_UNIT_ID_QL06', 'LEVEL3_UNIT_ID_QL07', 
'LEVEL3_UNIT_ID_QT01', 'LEVEL3_UNIT_ID_QT02', 'LEVEL3_UNIT_ID_QT03','LEVEL3_UNIT_ID_QT04', 'LEVEL3_UNIT_ID_QU01', 'LEVEL3_UNIT_ID_QU02', 
'LEVEL3_UNIT_ID_QU03', 'LEVEL3_UNIT_ID_QU04', 'LEVEL3_UNIT_ID_QU05','LEVEL3_UNIT_ID_QU06', 'LEVEL3_UNIT_ID_QU07', 'LEVEL3_UNIT_ID_QU08', 
'LEVEL3_UNIT_ID_QY01', 'LEVEL3_UNIT_ID_QY02', 'LEVEL3_UNIT_ID_QY03','LEVEL3_UNIT_ID_QY04', 'LEVEL3_UNIT_ID_R000', 'LEVEL3_UNIT_ID_RF00', 
'LEVEL3_UNIT_ID_RF01', 'LEVEL3_UNIT_ID_S000', 'LEVEL3_UNIT_ID_SA00','LEVEL3_UNIT_ID_SA01', 'LEVEL3_UNIT_ID_SB00', 'LEVEL3_UNIT_ID_SB01', 
'LEVEL3_UNIT_ID_SC00', 'LEVEL3_UNIT_ID_SC01', 'LEVEL3_UNIT_ID_SC02','LEVEL3_UNIT_ID_T000', 'LEVEL3_UNIT_ID_T0G0', 'LEVEL3_UNIT_ID_T0J0', 
'LEVEL3_UNIT_ID_TCD1', 'LEVEL3_UNIT_ID_TCD2', 'LEVEL3_UNIT_ID_TCD3','LEVEL3_UNIT_ID_TCP1', 'LEVEL3_UNIT_ID_TKD0', 'LEVEL3_UNIT_ID_TKP0', 
'LEVEL3_UNIT_ID_U000', 'LEVEL3_UNIT_ID_U0D0', 'LEVEL3_UNIT_ID_U0G0','LEVEL3_UNIT_ID_U0J0', 'LEVEL3_UNIT_ID_UCD0', 'LEVEL3_UNIT_ID_UCP0', 
'LEVEL3_UNIT_ID_UCP1', 'LEVEL3_UNIT_ID_UCP2', 'LEVEL3_UNIT_ID_UCP3','LEVEL3_UNIT_ID_UCP4', 'LEVEL3_UNIT_ID_UCP5', 'LEVEL3_UNIT_ID_UCP6', 
'LEVEL3_UNIT_ID_UCP7', 'LEVEL3_UNIT_ID_UCP8', 'LEVEL3_UNIT_ID_V000', 'LEVEL3_UNIT_ID_V100', 'LEVEL3_UNIT_ID_V101', 'LEVEL3_UNIT_ID_V102', 
'LEVEL3_UNIT_ID_V103', 'LEVEL3_UNIT_ID_V104', 'LEVEL3_UNIT_ID_V105', 'LEVEL3_UNIT_ID_V106', 'LEVEL3_UNIT_ID_V200', 'LEVEL3_UNIT_ID_V201', 
'LEVEL3_UNIT_ID_V300', 'LEVEL3_UNIT_ID_V301', 'LEVEL3_UNIT_ID_V401', 'LEVEL3_UNIT_ID_V402', 'LEVEL3_UNIT_ID_V403', 'LEVEL3_UNIT_ID_V404', 
'LEVEL3_UNIT_ID_V500', 'LEVEL3_UNIT_ID_V501', 'LEVEL3_UNIT_ID_V502', 'LEVEL3_UNIT_ID_W000', 'LEVEL3_UNIT_ID_W100', 'LEVEL3_UNIT_ID_W101', 
'LEVEL3_UNIT_ID_W102', 'LEVEL3_UNIT_ID_W200', 'LEVEL3_UNIT_ID_W201','LEVEL3_UNIT_ID_W202', 'LEVEL3_UNIT_ID_WA00', 'LEVEL3_UNIT_ID_WA01', 
'LEVEL3_UNIT_ID_WA02', 'LEVEL3_UNIT_ID_WA03', 'LEVEL3_UNIT_ID_WA04', 'LEVEL3_UNIT_ID_WB00', 'LEVEL3_UNIT_ID_WB01', 'LEVEL3_UNIT_ID_WC00',
'LEVEL3_UNIT_ID_WC01', 'LEVEL3_UNIT_ID_WC02', 'LEVEL3_UNIT_ID_WD00','LEVEL3_UNIT_ID_WD01', 'LEVEL3_UNIT_ID_WD02', 'LEVEL3_UNIT_ID_WE00', 
'LEVEL3_UNIT_ID_WE01', 'LEVEL3_UNIT_ID_WF00', 'LEVEL3_UNIT_ID_WF01','LEVEL3_UNIT_ID_WF02', 'LEVEL3_UNIT_ID_WF03', 'LEVEL3_UNIT_ID_WF04', 
'LEVEL3_UNIT_ID_WG00', 'LEVEL3_UNIT_ID_WG01', 'LEVEL3_UNIT_ID_WG02','LEVEL3_UNIT_ID_WH00', 'LEVEL3_UNIT_ID_WH01', 'LEVEL3_UNIT_ID_WH02',
'LEVEL3_UNIT_ID_WH03', 'LEVEL3_UNIT_ID_X000', 'LEVEL3_UNIT_ID_X001','LEVEL3_UNIT_ID_X0F0', 'LEVEL3_UNIT_ID_Y000', 'LEVEL3_UNIT_ID_Y0D0', 
'LEVEL3_UNIT_ID_Y0G0', 'LEVEL3_UNIT_ID_Y0J0', 'LEVEL3_UNIT_ID_YCD0','LEVEL3_UNIT_ID_YCP0', 'LEVEL3_UNIT_ID_YCP1', 'LEVEL3_UNIT_ID_YKD0', 
'LEVEL3_UNIT_ID_YKP0', 'LEVEL3_UNIT_ID_Z000', 'LEVEL3_UNIT_ID_ZA01', 'LEVEL3_UNIT_ID_ZA02', 'LEVEL3_UNIT_ID_ZA03', 'LEVEL3_UNIT_ID_ZA04', 
'LEVEL3_UNIT_ID_ZD01', 'LEVEL3_UNIT_ID_ZD02', 'LEVEL3_UNIT_ID_ZE00','LEVEL3_UNIT_ID_ZE01', 'LEVEL3_UNIT_ID_ZF00', 'LEVEL3_UNIT_ID_ZF01', 
                                                              'LEVEL3_UNIT_ID_ZH01', 'LEVEL3_UNIT_ID_ZH02', 'LEVEL3_UNIT_ID_ZI01', 'LEVEL3_UNIT_ID_ZI02', 
                                                              'LEVEL3_UNIT_ID_ZK00', 'LEVEL3_UNIT_ID_ZK01', 'LEVEL3_UNIT_ID_ZK02', 'LEVEL3_UNIT_ID_ZK03', 
                                                              'LEVEL3_UNIT_ID_ZK04', 'LEVEL3_UNIT_ID_ZK05', 'LEVEL3_UNIT_ID_ZL01', 'LEVEL3_UNIT_ID_ZL02', 
                                                              'LEVEL3_UNIT_ID_ZL03', 'LEVEL3_UNIT_ID_ZL04', 'LEVEL3_UNIT_ID_ZL05', 'LEVEL3_UNIT_ID_ZL06', 
                                                              'LEVEL3_UNIT_ID_ZL07', 'LEVEL3_UNIT_ID_ZL08', 'LEVEL3_UNIT_ID_ZL09', 'LEVEL3_UNIT_ID_ZL10', 
                                                              'LEVEL3_UNIT_ID_ZL11', 'LEVEL3_UNIT_ID_ZL12', 'LEVEL3_UNIT_ID_ZL13', 'LEVEL3_UNIT_ID_ZL14', 
                                                              'LEVEL3_UNIT_ID_ZL15', 'LEVEL3_UNIT_ID_ZL16', 'LEVEL3_UNIT_ID_ZL17', 'LEVEL3_UNIT_ID_ZL18', 
                                                              'LEVEL3_UNIT_ID_ZL19', 'LEVEL3_UNIT_ID_ZL22', 'LEVEL3_UNIT_ID_ZL23', 'LEVEL3_UNIT_ID_ZL24', 
                                                              'LEVEL3_UNIT_ID_ZL25', 'LEVEL3_UNIT_ID_ZL26', 'LEVEL3_UNIT_ID_ZL28', 'LEVEL3_UNIT_ID_ZMF0', 
                                                              'LEVEL3_UNIT_ID_ZN00', 'LEVEL3_UNIT_ID_ZN01', 'LEVEL3_UNIT_ID_ZP00', 'LEVEL3_UNIT_ID_ZP01', 
                                                              'LEVEL3_UNIT_ID_ZP02', 'LEVEL3_UNIT_ID_ZP03', 'LEVEL3_UNIT_ID_ZP05', 'LEVEL3_UNIT_ID_ZQ00', 
                                                              'LEVEL3_UNIT_ID_ZQ01', 'LEVEL3_UNIT_ID_ZQ02', 'LEVEL3_UNIT_ID_ZQ03', 'LEVEL3_UNIT_ID_ZQ04',
                                                              'LEVEL3_UNIT_ID_ZQ05', 'LEVEL3_UNIT_ID_ZQ06', 'LEVEL3_UNIT_ID_ZQ07', 'LEVEL3_UNIT_ID_ZS00',
                                                              'LEVEL3_UNIT_ID_ZS01', 'LEVEL3_UNIT_ID_ZS03', 'LEVEL3_UNIT_ID_ZS04', 'LEVEL3_UNIT_ID_ZT00', 
                                                              'LEVEL3_UNIT_ID_ZT01', 'LEVEL3_UNIT_ID_ZT02', 'LEVEL3_UNIT_ID_ZT03', 'LEVEL3_UNIT_ID_ZT04', 
                                                              'LEVEL3_UNIT_ID_ZT05', 'LEVEL2_UNIT_ID_A000', 'LEVEL2_UNIT_ID_AA30', 'LEVEL2_UNIT_ID_B000', 
                                                              'LEVEL2_UNIT_ID_C000', 'LEVEL2_UNIT_ID_D000', 'LEVEL2_UNIT_ID_E000', 'LEVEL2_UNIT_ID_F000', 
                                                              'LEVEL2_UNIT_ID_G000', 'LEVEL2_UNIT_ID_G100', 'LEVEL2_UNIT_ID_G200', 'LEVEL2_UNIT_ID_GB00', 
                                                              'LEVEL2_UNIT_ID_GC00', 'LEVEL2_UNIT_ID_GD00', 'LEVEL2_UNIT_ID_GE00', 'LEVEL2_UNIT_ID_GF00', 
                                                              'LEVEL2_UNIT_ID_GG00', 'LEVEL2_UNIT_ID_GH00', 'LEVEL2_UNIT_ID_GI00', 'LEVEL2_UNIT_ID_H000', 
                                                              'LEVEL2_UNIT_ID_I000', 'LEVEL2_UNIT_ID_I100', 'LEVEL2_UNIT_ID_I200', 'LEVEL2_UNIT_ID_I300', 
                                                              'LEVEL2_UNIT_ID_J000', 'LEVEL2_UNIT_ID_J100', 'LEVEL2_UNIT_ID_K000', 'LEVEL2_UNIT_ID_L000', 
                                                              'LEVEL2_UNIT_ID_M000', 'LEVEL2_UNIT_ID_N000', 'LEVEL2_UNIT_ID_O000', 'LEVEL2_UNIT_ID_P000', 
                                                              'LEVEL2_UNIT_ID_P200', 'LEVEL2_UNIT_ID_Q000', 'LEVEL2_UNIT_ID_QA00', 'LEVEL2_UNIT_ID_QB00', 
                                                              'LEVEL2_UNIT_ID_QC00', 'LEVEL2_UNIT_ID_QE00', 'LEVEL2_UNIT_ID_QF00', 'LEVEL2_UNIT_ID_R000', 
                                                              'LEVEL2_UNIT_ID_RF00', 'LEVEL2_UNIT_ID_S000', 'LEVEL2_UNIT_ID_SA00', 'LEVEL2_UNIT_ID_SB00',
                                                              'LEVEL2_UNIT_ID_SC00', 'LEVEL2_UNIT_ID_T000', 'LEVEL2_UNIT_ID_U000', 'LEVEL2_UNIT_ID_V000', 
                                                              'LEVEL2_UNIT_ID_V100', 'LEVEL2_UNIT_ID_V200', 'LEVEL2_UNIT_ID_V300', 'LEVEL2_UNIT_ID_V400',
                                                              'LEVEL2_UNIT_ID_V500', 'LEVEL2_UNIT_ID_W000', 'LEVEL2_UNIT_ID_W100', 'LEVEL2_UNIT_ID_W200', 
                                                              'LEVEL2_UNIT_ID_WA00', 'LEVEL2_UNIT_ID_WB00', 'LEVEL2_UNIT_ID_WC00', 'LEVEL2_UNIT_ID_WD00', 
                                                              'LEVEL2_UNIT_ID_WE00', 'LEVEL2_UNIT_ID_WF00', 'LEVEL2_UNIT_ID_WG00', 'LEVEL2_UNIT_ID_WH00', 
                                                              'LEVEL2_UNIT_ID_X000', 'LEVEL2_UNIT_ID_Y000', 'LEVEL2_UNIT_ID_Z000', 'LEVEL2_UNIT_ID_ZA00', 
                                                              'LEVEL2_UNIT_ID_ZE00', 'LEVEL2_UNIT_ID_ZK00', 'LEVEL2_UNIT_ID_ZN00', 'LEVEL2_UNIT_ID_ZP00', 
                                                              'LEVEL2_UNIT_ID_ZQ00', 'LEVEL2_UNIT_ID_ZS00', 'LEVEL2_UNIT_ID_ZT00', 'LEVEL1_UNIT_ID_AA00',
                                                              'LEVEL1_UNIT_ID_G000', 'LEVEL1_UNIT_ID_N000', 'LEVEL1_UNIT_ID_Q000', 'LEVEL1_UNIT_ID_R000',
                                                              'LEVEL1_UNIT_ID_S000', 'LEVEL1_UNIT_ID_V000', 'LEVEL1_UNIT_ID_W000', 'LEVEL1_UNIT_ID_Z000', 
                                                              'interval_year_y', 'promotion_x', 'promotion_y', 'promotion_total', '3year_promotion', '3_5year_promotion',
                                                              '5up_year_promotion', '3year_promotion_new', '3_5year_promotion_new', '5up_year_promotion_new', 'ENTER_DATE_year',
                                                              'ENTER_DATE_month', 'ENTER_DATE_day', 'START_DATE_year', 'START_DATE_month', 'START_DATE_day', 'END_DATE_YEAR', 
                                                              'END_DATE_MONTH', 'END_DATE_DATE', 'TITLE_DATE_year', 'TITLE_DATE_month', 'TITLE_DATE_day',  
                                                              '2008/12', '2009/01', '2009/02', '2009/03', '2009/04', '2009/05', '2009/06', '2009/07', '2009/08', '2009/09',
                                                              '2009/10', '2009/11', '2009/12', '2010/01', '2010/02', '2010/03', '2010/04', '2010/05', '2010/06', '2010/07',
                                                              '2010/08', '2010/09', '2010/10', '2010/11', '2010/12', '2011/01', '2011/02', '2011/03', '2011/04', '2011/05', 
                                                              '2011/06', '2011/07', '2011/08', '2011/09', '2011/10', '2011/11', '2011/12', '2012/01', '2012/02', '2012/03', 
                                                              '2012/04', '2012/05', '2012/06', '2012/07', '2012/08', '2012/09', '2012/10', '2012/11', '2012/12', '2013/01',
                                                              '2013/02', '2013/03', '2013/04', '2013/05', '2013/06', '2013/07', '2013/08', '2013/09', '2013/10', '2013/11', 
                                                              '2013/12', '2014/01', '2014/02', '2014/03', '2014/04', '2014/05', '2014/06', '2014/07', '2014/08', '2014/09', 
                                                              '2014/10', '2014/11', '2014/12', '2015/01', '2015/02', '2015/03', '2015/04', '2015/05', '2015/06', '2015/07', 
                                                              '2015/08', '2015/09', '2015/10', '2015/11', '2015/12', '2016/01', '2016/02', '2016/03', '2016/04', '2016/05', 
                                                              '2016/06', '2016/07', '2016/08', '2016/09', '2016/10', '2016/11', '2016/12', '2017/01', '2017/02', '2017/03',
                                                              '2017/04', '2017/05', '2017/06', '2017/07', '2017/08', '2017/09', '2017/10', '2017/11', '2017/12', '2018/01', 
                                                              '2018/02', '2018/03', '2018/04', '2018/05', '2018/06', '2018/07', '2018/08', '2018/09', '2018/10', '2018/11', 
                                                              '2018/12', '2019/01', '2019/02', '2019/03', '2019/04', '2019/05', '2019/06', '2019/07', '2019/08', '2019/09', 
                                                              '2019/10', '2019/11', '2019/12', '2020/01', '2020/02', '2020/03', '2020/04', '2020/05', '2020/06', '2020/07', 
                                                              '2020/08', '2020/09', '2020/10', '2020/11', '2020/12', '2021/01', '2021/02', '2021/03', '2021/04', '2021/05', 
                                                              '2021/06', '2021/07', '2021/08', '2021/09', '2021/10', '2021/11', '2021/12', '2022/01', '2022/02', '2022/03',
                                                              '2022/04', '2022/05', '2022/06', '2022/07', '2022/08', '2022/09', '2022/10', '2022/11', '2022/12', '2023/01', 
                                                              '2023/02', '2023/03', '2023/04', '2023/05', '2023/06', '2023/07', '2023/08', '2023/09', '2023/10', '2023/11', 
                                                              '2023/12', '2024/01', '2024/02', '2024/03', '2024/04', '2024/05', '2024/06', '2024/07', '2024/08', '2024/09','2024/10','2024/11','attraction', 'YYYY-NO', 'ABSN_DAY'])

df_attrition_ped_3.to_csv('df_attrition_ped_3.csv',encoding='utf8')
df_attrition_ped_3



# In[44]:


#df_train = pd.read_excel('X_TRAIN.xlsx')


from sklearn.preprocessing import LabelEncoder
df_attrition_ped_3 = df_attrition_ped_3.fillna(0)
# 對每個欄位進行逐一 LabelEncoder 編碼

label_encoders = {}

for column in df_attrition_ped_3.columns:
    if df_attrition_ped_3[column].dtype == 'object' or df_attrition_ped_3[column].dtype == 'mixed':
        # 將所有值轉換為字符串
        df_attrition_ped_3[column] = df_attrition_ped_3[column].astype(str)
        
        # 為每個欄位初始化一個新的 LabelEncoder
        le = LabelEncoder()
        
        # 進行編碼
        df_attrition_ped_3[column] = le.fit_transform(df_attrition_ped_3[column])
        
        # 儲存該欄位對應的 LabelEncoder 以便反轉
        label_encoders[column] = le
        
print(df_attrition_ped_3)

print (df_attrition_ped_3.dtypes)


# In[45]:


#df_attrition_ped_3.to_excel('df_attrition_ped_3_202409.xlsx')


# In[46]:


print(df_attrition_ped_3.columns)


# In[47]:


df_test = df_attrition_ped_3.groupby(['EMP_NO']).tail(1)
#df_test = df_attrition_ped_3
df_test = df_test[df_test['attraction']==0]
df_test


# In[48]:


df_train = df_attrition_ped_3.drop(df_test.index)
df_train


# In[49]:


df_train['attraction'].value_counts()


# ## Train_test_split
# 

# In[ ]:





# In[58]:


print (len(df_train.columns))
#df_train.to_excel('df_train_202409.xlsx')


# In[82]:


# 特徵與標籤
X = df_train[['EMP_NO','EMP_NAME','SEX_FLAG',
# 'ENTER_DATE',
# 'START_DATE',
 'CHANGE_TYPE',
 'EMP_TYPE',
 'EDUCATION',
 'DEPT_ID',
 'TITLE_ID',
 #'TITLE_DATE',
'FUNC_ID', 'FUNC_DATE','JOBGRADE_ID', 'JOBLEVEL_ID', 'GRADE_DATE', 'CHANGE_NO',
'UPD_TIME', 'UNIT_TYPE', 'DEPT_LEVEL', 'EXIST_FLAG','IS_DC_CENTER', 'LEVEL2_IS_DC_CENTER', 'ACTUAL_PARENT_UNIT_ID',
'SLRY_UNIT_ID', 'age', 'interval', 'interval_year_x', 'UNIT_ID_A000','UNIT_ID_A001', 'UNIT_ID_A0B0', 'UNIT_ID_A0C0', 'UNIT_ID_A0M0',
'UNIT_ID_A0T0', 'UNIT_ID_AA30', 'UNIT_ID_AA31', 'UNIT_ID_AA32','UNIT_ID_B0P0', 'UNIT_ID_C000', 'UNIT_ID_C001', 'UNIT_ID_C002', 
'UNIT_ID_C003', 'UNIT_ID_C004', 'UNIT_ID_D000', 'UNIT_ID_D0D1','UNIT_ID_D0D2', 'UNIT_ID_D0G0', 'UNIT_ID_D0J0', 'UNIT_ID_DBP0', 
'UNIT_ID_DCD0', 'UNIT_ID_DCP0', 'UNIT_ID_DFD0', 'UNIT_ID_DFP0','UNIT_ID_DHD0', 'UNIT_ID_DHG0', 'UNIT_ID_DHP0', 'UNIT_ID_DKD0', 
'UNIT_ID_DKP0', 'UNIT_ID_DKP1', 'UNIT_ID_E000', 'UNIT_ID_E0G0','UNIT_ID_E0H0', 'UNIT_ID_E0I0', 'UNIT_ID_E0J0', 'UNIT_ID_E0P0', 
'UNIT_ID_E0Q0', 'UNIT_ID_E0R0', 'UNIT_ID_F000', 'UNIT_ID_F0A0','UNIT_ID_F0F0', 'UNIT_ID_F0T0', 'UNIT_ID_G000', 'UNIT_ID_G100', 
'UNIT_ID_G101', 'UNIT_ID_G102', 'UNIT_ID_G103', 'UNIT_ID_G104','UNIT_ID_G105', 'UNIT_ID_G106', 'UNIT_ID_G200', 'UNIT_ID_G201', 
'UNIT_ID_G202', 'UNIT_ID_G203', 'UNIT_ID_GA01', 'UNIT_ID_GA02','UNIT_ID_GA03', 'UNIT_ID_GB00', 'UNIT_ID_GB01', 'UNIT_ID_GC00', 
'UNIT_ID_GC01', 'UNIT_ID_GC02', 'UNIT_ID_GC03', 'UNIT_ID_GD00','UNIT_ID_GD01', 'UNIT_ID_GD02', 'UNIT_ID_GE01', 'UNIT_ID_GE02', 
'UNIT_ID_GE03', 'UNIT_ID_GF00', 'UNIT_ID_GF01', 'UNIT_ID_GF02','UNIT_ID_GG00', 'UNIT_ID_GG01', 'UNIT_ID_GH00', 'UNIT_ID_GH01', 
'UNIT_ID_GH02', 'UNIT_ID_GI00', 'UNIT_ID_GI01', 'UNIT_ID_GI02','UNIT_ID_GI03', 'UNIT_ID_GI04', 'UNIT_ID_H000', 'UNIT_ID_H0G0', 
'UNIT_ID_H0J0', 'UNIT_ID_HCD0', 'UNIT_ID_HCP0', 'UNIT_ID_I000','UNIT_ID_I0E0', 'UNIT_ID_I0P0', 'UNIT_ID_I0S0', 'UNIT_ID_I100', 
'UNIT_ID_I101', 'UNIT_ID_I102', 'UNIT_ID_I103', 'UNIT_ID_I104','UNIT_ID_I105', 'UNIT_ID_I106', 'UNIT_ID_I200', 'UNIT_ID_I201', 
'UNIT_ID_I202', 'UNIT_ID_I301', 'UNIT_ID_I302', 'UNIT_ID_J000','UNIT_ID_J0J0', 'UNIT_ID_J100', 'UNIT_ID_J101', 'UNIT_ID_J102', 
'UNIT_ID_J103', 'UNIT_ID_J104', 'UNIT_ID_K000', 'UNIT_ID_K0G0','UNIT_ID_K0J0', 'UNIT_ID_KCD1', 'UNIT_ID_KCD2', 'UNIT_ID_KCD3', 
'UNIT_ID_KCP1', 'UNIT_ID_KKD0', 'UNIT_ID_KKP0', 'UNIT_ID_L000','UNIT_ID_L0D1', 'UNIT_ID_L0D2', 'UNIT_ID_L0D3', 'UNIT_ID_L0G0', 
'UNIT_ID_L0J0', 'UNIT_ID_L0P0', 'UNIT_ID_L0P3', 'UNIT_ID_LCD0','UNIT_ID_LCP0', 'UNIT_ID_LFD0', 'UNIT_ID_LFP0', 'UNIT_ID_LKD0', 
'UNIT_ID_LKP0', 'UNIT_ID_LWD1', 'UNIT_ID_M000', 'UNIT_ID_M0A0','UNIT_ID_M0F0', 'UNIT_ID_M0H0', 'UNIT_ID_N000', 'UNIT_ID_O000', 
'UNIT_ID_O0F0', 'UNIT_ID_O0M0', 'UNIT_ID_P000', 'UNIT_ID_P0P0','UNIT_ID_P0T0', 'UNIT_ID_P101', 'UNIT_ID_P102', 'UNIT_ID_P200', 
'UNIT_ID_P201', 'UNIT_ID_P202', 'UNIT_ID_P203', 'UNIT_ID_Q000','UNIT_ID_QA00', 'UNIT_ID_QA01', 'UNIT_ID_QA02', 'UNIT_ID_QA03', 
'UNIT_ID_QB00', 'UNIT_ID_QB01', 'UNIT_ID_QB02', 'UNIT_ID_QC00','UNIT_ID_QC01', 'UNIT_ID_QC02', 'UNIT_ID_QC03', 'UNIT_ID_QD01', 
'UNIT_ID_QD02', 'UNIT_ID_QD03', 'UNIT_ID_QD04', 'UNIT_ID_QD05','UNIT_ID_QD06', 'UNIT_ID_QD07', 'UNIT_ID_QD08', 'UNIT_ID_QE00', 
'UNIT_ID_QE01', 'UNIT_ID_QE02', 'UNIT_ID_QE03', 'UNIT_ID_QE04','UNIT_ID_QE05', 'UNIT_ID_QE06', 'UNIT_ID_QE07', 'UNIT_ID_QE08', 
'UNIT_ID_QE09', 'UNIT_ID_QF00', 'UNIT_ID_QF01', 'UNIT_ID_QF02','UNIT_ID_QF03', 'UNIT_ID_QF04', 'UNIT_ID_QF06', 'UNIT_ID_QF07', 
'UNIT_ID_QK01', 'UNIT_ID_QK02', 'UNIT_ID_QK03', 'UNIT_ID_QK04','UNIT_ID_QK05', 'UNIT_ID_QK06', 'UNIT_ID_QK07', 'UNIT_ID_QL01', 
'UNIT_ID_QL02', 'UNIT_ID_QL04', 'UNIT_ID_QL05', 'UNIT_ID_QL06','UNIT_ID_QL07', 'UNIT_ID_QT01', 'UNIT_ID_QT02', 'UNIT_ID_QT03', 
'UNIT_ID_QT04', 'UNIT_ID_QU01', 'UNIT_ID_QU02', 'UNIT_ID_QU03','UNIT_ID_QU04', 'UNIT_ID_QU05', 'UNIT_ID_QU06', 'UNIT_ID_QU07', 
'UNIT_ID_QU08', 'UNIT_ID_QY01', 'UNIT_ID_QY02', 'UNIT_ID_QY03','UNIT_ID_QY04', 'UNIT_ID_R000', 'UNIT_ID_RF00', 'UNIT_ID_RF01', 
'UNIT_ID_S000', 'UNIT_ID_SA00', 'UNIT_ID_SA01', 'UNIT_ID_SB00','UNIT_ID_SB01', 'UNIT_ID_SC00', 'UNIT_ID_SC01', 'UNIT_ID_SC02', 
'UNIT_ID_T000', 'UNIT_ID_T0G0', 'UNIT_ID_T0J0', 'UNIT_ID_TCD1','UNIT_ID_TCD2', 'UNIT_ID_TCD3', 'UNIT_ID_TCP1', 'UNIT_ID_TKD0', 
'UNIT_ID_TKP0', 'UNIT_ID_U000', 'UNIT_ID_U0D0', 'UNIT_ID_U0G0','UNIT_ID_U0J0', 'UNIT_ID_UCD0', 'UNIT_ID_UCP0', 'UNIT_ID_UCP1', 
'UNIT_ID_UCP2', 'UNIT_ID_UCP3', 'UNIT_ID_UCP4', 'UNIT_ID_UCP5','UNIT_ID_UCP6', 'UNIT_ID_UCP7', 'UNIT_ID_UCP8', 'UNIT_ID_V000', 
'UNIT_ID_V100', 'UNIT_ID_V101', 'UNIT_ID_V102', 'UNIT_ID_V103','UNIT_ID_V104', 'UNIT_ID_V105', 'UNIT_ID_V106', 'UNIT_ID_V200', 
'UNIT_ID_V201', 'UNIT_ID_V300', 'UNIT_ID_V301', 'UNIT_ID_V401','UNIT_ID_V402', 'UNIT_ID_V403', 'UNIT_ID_V404', 'UNIT_ID_V500', 
'UNIT_ID_V501', 'UNIT_ID_V502', 'UNIT_ID_W000', 'UNIT_ID_W100','UNIT_ID_W101', 'UNIT_ID_W102', 'UNIT_ID_W200', 'UNIT_ID_W201', 
'UNIT_ID_W202', 'UNIT_ID_WA00', 'UNIT_ID_WA01', 'UNIT_ID_WA02','UNIT_ID_WA03', 'UNIT_ID_WA04', 'UNIT_ID_WB00', 'UNIT_ID_WB01', 
'UNIT_ID_WC00', 'UNIT_ID_WC01', 'UNIT_ID_WC02', 'UNIT_ID_WD00','UNIT_ID_WD01', 'UNIT_ID_WD02', 'UNIT_ID_WE00', 'UNIT_ID_WE01', 
'UNIT_ID_WF00', 'UNIT_ID_WF01', 'UNIT_ID_WF02', 'UNIT_ID_WF03','UNIT_ID_WF04', 'UNIT_ID_WG00', 'UNIT_ID_WG01', 'UNIT_ID_WG02', 
'UNIT_ID_WH00', 'UNIT_ID_WH01', 'UNIT_ID_WH02', 'UNIT_ID_WH03','UNIT_ID_X000', 'UNIT_ID_X001', 'UNIT_ID_X0F0', 'UNIT_ID_Y000', 
'UNIT_ID_Y0D0', 'UNIT_ID_Y0G0', 'UNIT_ID_Y0J0', 'UNIT_ID_YCD0','UNIT_ID_YCP0', 'UNIT_ID_YCP1', 'UNIT_ID_YKD0', 'UNIT_ID_YKP0', 
'UNIT_ID_Z000', 'UNIT_ID_ZA01', 'UNIT_ID_ZA02', 'UNIT_ID_ZA03','UNIT_ID_ZA04', 'UNIT_ID_ZD01', 'UNIT_ID_ZD02', 'UNIT_ID_ZE00', 
'UNIT_ID_ZE01', 'UNIT_ID_ZF00', 'UNIT_ID_ZF01', 'UNIT_ID_ZH01','UNIT_ID_ZH02', 'UNIT_ID_ZI01', 'UNIT_ID_ZI02', 'UNIT_ID_ZK00', 
'UNIT_ID_ZK01', 'UNIT_ID_ZK02', 'UNIT_ID_ZK03', 'UNIT_ID_ZK04','UNIT_ID_ZK05', 'UNIT_ID_ZL01', 'UNIT_ID_ZL02', 'UNIT_ID_ZL03', 
'UNIT_ID_ZL04', 'UNIT_ID_ZL05', 'UNIT_ID_ZL06', 'UNIT_ID_ZL07','UNIT_ID_ZL08', 'UNIT_ID_ZL09', 'UNIT_ID_ZL10', 'UNIT_ID_ZL11', 
'UNIT_ID_ZL12', 'UNIT_ID_ZL13', 'UNIT_ID_ZL14', 'UNIT_ID_ZL15','UNIT_ID_ZL16', 'UNIT_ID_ZL17', 'UNIT_ID_ZL18', 'UNIT_ID_ZL19', 
'UNIT_ID_ZL22', 'UNIT_ID_ZL23', 'UNIT_ID_ZL24', 'UNIT_ID_ZL25','UNIT_ID_ZL26', 'UNIT_ID_ZL28', 'UNIT_ID_ZMF0', 'UNIT_ID_ZN00', 
'UNIT_ID_ZN01', 'UNIT_ID_ZP00', 'UNIT_ID_ZP01', 'UNIT_ID_ZP02','UNIT_ID_ZP03', 'UNIT_ID_ZP05', 'UNIT_ID_ZQ00', 'UNIT_ID_ZQ01', 
'UNIT_ID_ZQ02', 'UNIT_ID_ZQ03', 'UNIT_ID_ZQ04', 'UNIT_ID_ZQ05','UNIT_ID_ZQ06', 'UNIT_ID_ZQ07', 'UNIT_ID_ZS00', 'UNIT_ID_ZS01', 
'UNIT_ID_ZS03', 'UNIT_ID_ZS04', 'UNIT_ID_ZT00', 'UNIT_ID_ZT01','UNIT_ID_ZT02', 'UNIT_ID_ZT03', 'UNIT_ID_ZT04', 'UNIT_ID_ZT05', 
'PARENT_UNIT_ID_A000', 'PARENT_UNIT_ID_AA30', 'PARENT_UNIT_ID_B000','PARENT_UNIT_ID_C000', 'PARENT_UNIT_ID_D000', 'PARENT_UNIT_ID_E000', 
'PARENT_UNIT_ID_F000', 'PARENT_UNIT_ID_G000', 'PARENT_UNIT_ID_G100','PARENT_UNIT_ID_G200', 'PARENT_UNIT_ID_GB00', 'PARENT_UNIT_ID_GC00', 
'PARENT_UNIT_ID_GD00', 'PARENT_UNIT_ID_GE00', 'PARENT_UNIT_ID_GF00','PARENT_UNIT_ID_GG00', 'PARENT_UNIT_ID_GH00', 'PARENT_UNIT_ID_GI00', 
'PARENT_UNIT_ID_H000', 'PARENT_UNIT_ID_I000', 'PARENT_UNIT_ID_I100','PARENT_UNIT_ID_I200', 'PARENT_UNIT_ID_I300', 'PARENT_UNIT_ID_J000', 
'PARENT_UNIT_ID_J100', 'PARENT_UNIT_ID_K000', 'PARENT_UNIT_ID_L000','PARENT_UNIT_ID_M000', 'PARENT_UNIT_ID_N000', 'PARENT_UNIT_ID_O000', 
'PARENT_UNIT_ID_P000', 'PARENT_UNIT_ID_P200', 'PARENT_UNIT_ID_Q000','PARENT_UNIT_ID_QA00', 'PARENT_UNIT_ID_QB00', 'PARENT_UNIT_ID_QC00', 
'PARENT_UNIT_ID_QE00', 'PARENT_UNIT_ID_QF00', 'PARENT_UNIT_ID_R000','PARENT_UNIT_ID_RF00', 'PARENT_UNIT_ID_S000', 'PARENT_UNIT_ID_SA00', 
'PARENT_UNIT_ID_SB00', 'PARENT_UNIT_ID_SC00', 'PARENT_UNIT_ID_T000','PARENT_UNIT_ID_U000', 'PARENT_UNIT_ID_V000', 'PARENT_UNIT_ID_V100', 
'PARENT_UNIT_ID_V200', 'PARENT_UNIT_ID_V300', 'PARENT_UNIT_ID_V400','PARENT_UNIT_ID_V500', 'PARENT_UNIT_ID_W000', 'PARENT_UNIT_ID_W100', 
'PARENT_UNIT_ID_W200', 'PARENT_UNIT_ID_WA00', 'PARENT_UNIT_ID_WB00','PARENT_UNIT_ID_WC00', 'PARENT_UNIT_ID_WD00', 'PARENT_UNIT_ID_WE00', 
'PARENT_UNIT_ID_WF00', 'PARENT_UNIT_ID_WG00', 'PARENT_UNIT_ID_WH00','PARENT_UNIT_ID_X000', 'PARENT_UNIT_ID_Y000', 'PARENT_UNIT_ID_Z000', 
'PARENT_UNIT_ID_ZA00', 'PARENT_UNIT_ID_ZE00', 'PARENT_UNIT_ID_ZK00','PARENT_UNIT_ID_ZN00', 'PARENT_UNIT_ID_ZP00', 'PARENT_UNIT_ID_ZQ00', 
'PARENT_UNIT_ID_ZS00', 'PARENT_UNIT_ID_ZT00', 'LEVEL3_UNIT_ID_A000','LEVEL3_UNIT_ID_A001', 'LEVEL3_UNIT_ID_A0B0', 'LEVEL3_UNIT_ID_A0C0',
'LEVEL3_UNIT_ID_A0M0', 'LEVEL3_UNIT_ID_A0T0', 'LEVEL3_UNIT_ID_AA30','LEVEL3_UNIT_ID_AA31', 'LEVEL3_UNIT_ID_AA32', 'LEVEL3_UNIT_ID_B0P0', 
'LEVEL3_UNIT_ID_C000', 'LEVEL3_UNIT_ID_C001', 'LEVEL3_UNIT_ID_C002','LEVEL3_UNIT_ID_C003', 'LEVEL3_UNIT_ID_C004', 'LEVEL3_UNIT_ID_D000', 
'LEVEL3_UNIT_ID_D0D1', 'LEVEL3_UNIT_ID_D0D2', 'LEVEL3_UNIT_ID_D0G0','LEVEL3_UNIT_ID_D0J0', 'LEVEL3_UNIT_ID_DBP0', 'LEVEL3_UNIT_ID_DCD0', 
'LEVEL3_UNIT_ID_DCP0', 'LEVEL3_UNIT_ID_DFD0', 'LEVEL3_UNIT_ID_DFP0','LEVEL3_UNIT_ID_DHD0', 'LEVEL3_UNIT_ID_DHG0', 'LEVEL3_UNIT_ID_DHP0', 
'LEVEL3_UNIT_ID_DKD0', 'LEVEL3_UNIT_ID_DKP0', 'LEVEL3_UNIT_ID_DKP1','LEVEL3_UNIT_ID_E000', 'LEVEL3_UNIT_ID_E0G0', 'LEVEL3_UNIT_ID_E0H0', 
'LEVEL3_UNIT_ID_E0I0', 'LEVEL3_UNIT_ID_E0J0', 'LEVEL3_UNIT_ID_E0P0','LEVEL3_UNIT_ID_E0Q0', 'LEVEL3_UNIT_ID_E0R0', 'LEVEL3_UNIT_ID_F000', 
'LEVEL3_UNIT_ID_F0A0', 'LEVEL3_UNIT_ID_F0F0', 'LEVEL3_UNIT_ID_F0T0','LEVEL3_UNIT_ID_G000', 'LEVEL3_UNIT_ID_G100', 'LEVEL3_UNIT_ID_G101', 
'LEVEL3_UNIT_ID_G102', 'LEVEL3_UNIT_ID_G103', 'LEVEL3_UNIT_ID_G104','LEVEL3_UNIT_ID_G105', 'LEVEL3_UNIT_ID_G106', 'LEVEL3_UNIT_ID_G200', 
'LEVEL3_UNIT_ID_G201', 'LEVEL3_UNIT_ID_G202', 'LEVEL3_UNIT_ID_G203','LEVEL3_UNIT_ID_GA01', 'LEVEL3_UNIT_ID_GA02', 'LEVEL3_UNIT_ID_GA03', 
'LEVEL3_UNIT_ID_GB00', 'LEVEL3_UNIT_ID_GB01', 'LEVEL3_UNIT_ID_GC00','LEVEL3_UNIT_ID_GC01', 'LEVEL3_UNIT_ID_GC02', 'LEVEL3_UNIT_ID_GC03', 
'LEVEL3_UNIT_ID_GD00', 'LEVEL3_UNIT_ID_GD01', 'LEVEL3_UNIT_ID_GD02', 'LEVEL3_UNIT_ID_GE01', 'LEVEL3_UNIT_ID_GE02', 'LEVEL3_UNIT_ID_GE03', 
'LEVEL3_UNIT_ID_GF00', 'LEVEL3_UNIT_ID_GF01', 'LEVEL3_UNIT_ID_GF02', 'LEVEL3_UNIT_ID_GG00', 'LEVEL3_UNIT_ID_GG01', 'LEVEL3_UNIT_ID_GH00', 
'LEVEL3_UNIT_ID_GH01', 'LEVEL3_UNIT_ID_GH02', 'LEVEL3_UNIT_ID_GI00', 'LEVEL3_UNIT_ID_GI01', 'LEVEL3_UNIT_ID_GI02', 'LEVEL3_UNIT_ID_GI03', 
'LEVEL3_UNIT_ID_GI04', 'LEVEL3_UNIT_ID_H000', 'LEVEL3_UNIT_ID_H0G0', 'LEVEL3_UNIT_ID_H0J0', 'LEVEL3_UNIT_ID_HCD0', 'LEVEL3_UNIT_ID_HCP0', 
'LEVEL3_UNIT_ID_I000', 'LEVEL3_UNIT_ID_I0E0', 'LEVEL3_UNIT_ID_I0P0', 'LEVEL3_UNIT_ID_I0S0', 'LEVEL3_UNIT_ID_I100', 'LEVEL3_UNIT_ID_I101', 
'LEVEL3_UNIT_ID_I102', 'LEVEL3_UNIT_ID_I103', 'LEVEL3_UNIT_ID_I104', 'LEVEL3_UNIT_ID_I105', 'LEVEL3_UNIT_ID_I106', 'LEVEL3_UNIT_ID_I200', 
'LEVEL3_UNIT_ID_I201', 'LEVEL3_UNIT_ID_I202', 'LEVEL3_UNIT_ID_I301', 'LEVEL3_UNIT_ID_I302', 'LEVEL3_UNIT_ID_J000', 'LEVEL3_UNIT_ID_J0J0', 
'LEVEL3_UNIT_ID_J100', 'LEVEL3_UNIT_ID_J101', 'LEVEL3_UNIT_ID_J102', 'LEVEL3_UNIT_ID_J103', 'LEVEL3_UNIT_ID_J104', 'LEVEL3_UNIT_ID_K000', 
'LEVEL3_UNIT_ID_K0G0', 'LEVEL3_UNIT_ID_K0J0', 'LEVEL3_UNIT_ID_KCD1', 'LEVEL3_UNIT_ID_KCD2', 'LEVEL3_UNIT_ID_KCD3', 'LEVEL3_UNIT_ID_KCP1', 
'LEVEL3_UNIT_ID_KKD0', 'LEVEL3_UNIT_ID_KKP0', 'LEVEL3_UNIT_ID_L000', 'LEVEL3_UNIT_ID_L0D1', 'LEVEL3_UNIT_ID_L0D2', 'LEVEL3_UNIT_ID_L0D3', 
'LEVEL3_UNIT_ID_L0G0', 'LEVEL3_UNIT_ID_L0J0', 'LEVEL3_UNIT_ID_L0P0', 'LEVEL3_UNIT_ID_L0P3', 'LEVEL3_UNIT_ID_LCD0', 'LEVEL3_UNIT_ID_LCP0', 
'LEVEL3_UNIT_ID_LFD0', 'LEVEL3_UNIT_ID_LFP0', 'LEVEL3_UNIT_ID_LKD0','LEVEL3_UNIT_ID_LKP0', 'LEVEL3_UNIT_ID_LWD1', 'LEVEL3_UNIT_ID_M000', 
'LEVEL3_UNIT_ID_M0A0', 'LEVEL3_UNIT_ID_M0F0', 'LEVEL3_UNIT_ID_M0H0','LEVEL3_UNIT_ID_N000', 'LEVEL3_UNIT_ID_O000', 'LEVEL3_UNIT_ID_O0F0', 
'LEVEL3_UNIT_ID_O0M0', 'LEVEL3_UNIT_ID_P000', 'LEVEL3_UNIT_ID_P0P0','LEVEL3_UNIT_ID_P0T0', 'LEVEL3_UNIT_ID_P101', 'LEVEL3_UNIT_ID_P102', 
'LEVEL3_UNIT_ID_P200', 'LEVEL3_UNIT_ID_P201', 'LEVEL3_UNIT_ID_P202','LEVEL3_UNIT_ID_P203', 'LEVEL3_UNIT_ID_Q000', 'LEVEL3_UNIT_ID_QA00', 
'LEVEL3_UNIT_ID_QA01', 'LEVEL3_UNIT_ID_QA02', 'LEVEL3_UNIT_ID_QA03','LEVEL3_UNIT_ID_QB00', 'LEVEL3_UNIT_ID_QB01', 'LEVEL3_UNIT_ID_QB02', 
'LEVEL3_UNIT_ID_QC00', 'LEVEL3_UNIT_ID_QC01', 'LEVEL3_UNIT_ID_QC02','LEVEL3_UNIT_ID_QC03', 'LEVEL3_UNIT_ID_QD01', 'LEVEL3_UNIT_ID_QD02', 
'LEVEL3_UNIT_ID_QD03', 'LEVEL3_UNIT_ID_QD04', 'LEVEL3_UNIT_ID_QD05','LEVEL3_UNIT_ID_QD06', 'LEVEL3_UNIT_ID_QD07', 'LEVEL3_UNIT_ID_QD08', 
'LEVEL3_UNIT_ID_QE00', 'LEVEL3_UNIT_ID_QE01', 'LEVEL3_UNIT_ID_QE02','LEVEL3_UNIT_ID_QE03', 'LEVEL3_UNIT_ID_QE04', 'LEVEL3_UNIT_ID_QE05', 
'LEVEL3_UNIT_ID_QE06', 'LEVEL3_UNIT_ID_QE07', 'LEVEL3_UNIT_ID_QE08','LEVEL3_UNIT_ID_QE09', 'LEVEL3_UNIT_ID_QF00', 'LEVEL3_UNIT_ID_QF01', 
'LEVEL3_UNIT_ID_QF02', 'LEVEL3_UNIT_ID_QF03', 'LEVEL3_UNIT_ID_QF04','LEVEL3_UNIT_ID_QF06', 'LEVEL3_UNIT_ID_QF07', 'LEVEL3_UNIT_ID_QK01', 
'LEVEL3_UNIT_ID_QK02', 'LEVEL3_UNIT_ID_QK03', 'LEVEL3_UNIT_ID_QK04','LEVEL3_UNIT_ID_QK05', 'LEVEL3_UNIT_ID_QK06', 'LEVEL3_UNIT_ID_QK07', 
'LEVEL3_UNIT_ID_QL01', 'LEVEL3_UNIT_ID_QL02', 'LEVEL3_UNIT_ID_QL04','LEVEL3_UNIT_ID_QL05', 'LEVEL3_UNIT_ID_QL06', 'LEVEL3_UNIT_ID_QL07', 
'LEVEL3_UNIT_ID_QT01', 'LEVEL3_UNIT_ID_QT02', 'LEVEL3_UNIT_ID_QT03','LEVEL3_UNIT_ID_QT04', 'LEVEL3_UNIT_ID_QU01', 'LEVEL3_UNIT_ID_QU02', 
'LEVEL3_UNIT_ID_QU03', 'LEVEL3_UNIT_ID_QU04', 'LEVEL3_UNIT_ID_QU05','LEVEL3_UNIT_ID_QU06', 'LEVEL3_UNIT_ID_QU07', 'LEVEL3_UNIT_ID_QU08', 
'LEVEL3_UNIT_ID_QY01', 'LEVEL3_UNIT_ID_QY02', 'LEVEL3_UNIT_ID_QY03','LEVEL3_UNIT_ID_QY04', 'LEVEL3_UNIT_ID_R000', 'LEVEL3_UNIT_ID_RF00', 
'LEVEL3_UNIT_ID_RF01', 'LEVEL3_UNIT_ID_S000', 'LEVEL3_UNIT_ID_SA00','LEVEL3_UNIT_ID_SA01', 'LEVEL3_UNIT_ID_SB00', 'LEVEL3_UNIT_ID_SB01', 
'LEVEL3_UNIT_ID_SC00', 'LEVEL3_UNIT_ID_SC01', 'LEVEL3_UNIT_ID_SC02','LEVEL3_UNIT_ID_T000', 'LEVEL3_UNIT_ID_T0G0', 'LEVEL3_UNIT_ID_T0J0', 
'LEVEL3_UNIT_ID_TCD1', 'LEVEL3_UNIT_ID_TCD2', 'LEVEL3_UNIT_ID_TCD3','LEVEL3_UNIT_ID_TCP1', 'LEVEL3_UNIT_ID_TKD0', 'LEVEL3_UNIT_ID_TKP0', 
'LEVEL3_UNIT_ID_U000', 'LEVEL3_UNIT_ID_U0D0', 'LEVEL3_UNIT_ID_U0G0','LEVEL3_UNIT_ID_U0J0', 'LEVEL3_UNIT_ID_UCD0', 'LEVEL3_UNIT_ID_UCP0', 
'LEVEL3_UNIT_ID_UCP1', 'LEVEL3_UNIT_ID_UCP2', 'LEVEL3_UNIT_ID_UCP3','LEVEL3_UNIT_ID_UCP4', 'LEVEL3_UNIT_ID_UCP5', 'LEVEL3_UNIT_ID_UCP6', 
'LEVEL3_UNIT_ID_UCP7', 'LEVEL3_UNIT_ID_UCP8', 'LEVEL3_UNIT_ID_V000', 'LEVEL3_UNIT_ID_V100', 'LEVEL3_UNIT_ID_V101', 'LEVEL3_UNIT_ID_V102', 
'LEVEL3_UNIT_ID_V103', 'LEVEL3_UNIT_ID_V104', 'LEVEL3_UNIT_ID_V105', 'LEVEL3_UNIT_ID_V106', 'LEVEL3_UNIT_ID_V200', 'LEVEL3_UNIT_ID_V201', 
'LEVEL3_UNIT_ID_V300', 'LEVEL3_UNIT_ID_V301', 'LEVEL3_UNIT_ID_V401', 'LEVEL3_UNIT_ID_V402', 'LEVEL3_UNIT_ID_V403', 'LEVEL3_UNIT_ID_V404', 
'LEVEL3_UNIT_ID_V500', 'LEVEL3_UNIT_ID_V501', 'LEVEL3_UNIT_ID_V502', 'LEVEL3_UNIT_ID_W000', 'LEVEL3_UNIT_ID_W100', 'LEVEL3_UNIT_ID_W101', 
'LEVEL3_UNIT_ID_W102', 'LEVEL3_UNIT_ID_W200', 'LEVEL3_UNIT_ID_W201','LEVEL3_UNIT_ID_W202', 'LEVEL3_UNIT_ID_WA00', 'LEVEL3_UNIT_ID_WA01', 
'LEVEL3_UNIT_ID_WA02', 'LEVEL3_UNIT_ID_WA03', 'LEVEL3_UNIT_ID_WA04', 'LEVEL3_UNIT_ID_WB00', 'LEVEL3_UNIT_ID_WB01', 'LEVEL3_UNIT_ID_WC00',
'LEVEL3_UNIT_ID_WC01', 'LEVEL3_UNIT_ID_WC02', 'LEVEL3_UNIT_ID_WD00','LEVEL3_UNIT_ID_WD01', 'LEVEL3_UNIT_ID_WD02', 'LEVEL3_UNIT_ID_WE00', 
'LEVEL3_UNIT_ID_WE01', 'LEVEL3_UNIT_ID_WF00', 'LEVEL3_UNIT_ID_WF01','LEVEL3_UNIT_ID_WF02', 'LEVEL3_UNIT_ID_WF03', 'LEVEL3_UNIT_ID_WF04', 
'LEVEL3_UNIT_ID_WG00', 'LEVEL3_UNIT_ID_WG01', 'LEVEL3_UNIT_ID_WG02','LEVEL3_UNIT_ID_WH00', 'LEVEL3_UNIT_ID_WH01', 'LEVEL3_UNIT_ID_WH02',
'LEVEL3_UNIT_ID_WH03', 'LEVEL3_UNIT_ID_X000', 'LEVEL3_UNIT_ID_X001','LEVEL3_UNIT_ID_X0F0', 'LEVEL3_UNIT_ID_Y000', 'LEVEL3_UNIT_ID_Y0D0', 
'LEVEL3_UNIT_ID_Y0G0', 'LEVEL3_UNIT_ID_Y0J0', 'LEVEL3_UNIT_ID_YCD0','LEVEL3_UNIT_ID_YCP0', 'LEVEL3_UNIT_ID_YCP1', 'LEVEL3_UNIT_ID_YKD0', 
'LEVEL3_UNIT_ID_YKP0', 'LEVEL3_UNIT_ID_Z000', 'LEVEL3_UNIT_ID_ZA01', 'LEVEL3_UNIT_ID_ZA02', 'LEVEL3_UNIT_ID_ZA03', 'LEVEL3_UNIT_ID_ZA04', 
'LEVEL3_UNIT_ID_ZD01', 'LEVEL3_UNIT_ID_ZD02', 'LEVEL3_UNIT_ID_ZE00','LEVEL3_UNIT_ID_ZE01', 'LEVEL3_UNIT_ID_ZF00', 'LEVEL3_UNIT_ID_ZF01', 
                                                              'LEVEL3_UNIT_ID_ZH01', 'LEVEL3_UNIT_ID_ZH02', 'LEVEL3_UNIT_ID_ZI01', 'LEVEL3_UNIT_ID_ZI02', 
                                                              'LEVEL3_UNIT_ID_ZK00', 'LEVEL3_UNIT_ID_ZK01', 'LEVEL3_UNIT_ID_ZK02', 'LEVEL3_UNIT_ID_ZK03', 
                                                              'LEVEL3_UNIT_ID_ZK04', 'LEVEL3_UNIT_ID_ZK05', 'LEVEL3_UNIT_ID_ZL01', 'LEVEL3_UNIT_ID_ZL02', 
                                                              'LEVEL3_UNIT_ID_ZL03', 'LEVEL3_UNIT_ID_ZL04', 'LEVEL3_UNIT_ID_ZL05', 'LEVEL3_UNIT_ID_ZL06', 
                                                              'LEVEL3_UNIT_ID_ZL07', 'LEVEL3_UNIT_ID_ZL08', 'LEVEL3_UNIT_ID_ZL09', 'LEVEL3_UNIT_ID_ZL10', 
                                                              'LEVEL3_UNIT_ID_ZL11', 'LEVEL3_UNIT_ID_ZL12', 'LEVEL3_UNIT_ID_ZL13', 'LEVEL3_UNIT_ID_ZL14', 
                                                              'LEVEL3_UNIT_ID_ZL15', 'LEVEL3_UNIT_ID_ZL16', 'LEVEL3_UNIT_ID_ZL17', 'LEVEL3_UNIT_ID_ZL18', 
                                                              'LEVEL3_UNIT_ID_ZL19', 'LEVEL3_UNIT_ID_ZL22', 'LEVEL3_UNIT_ID_ZL23', 'LEVEL3_UNIT_ID_ZL24', 
                                                              'LEVEL3_UNIT_ID_ZL25', 'LEVEL3_UNIT_ID_ZL26', 'LEVEL3_UNIT_ID_ZL28', 'LEVEL3_UNIT_ID_ZMF0', 
                                                              'LEVEL3_UNIT_ID_ZN00', 'LEVEL3_UNIT_ID_ZN01', 'LEVEL3_UNIT_ID_ZP00', 'LEVEL3_UNIT_ID_ZP01', 
                                                              'LEVEL3_UNIT_ID_ZP02', 'LEVEL3_UNIT_ID_ZP03', 'LEVEL3_UNIT_ID_ZP05', 'LEVEL3_UNIT_ID_ZQ00', 
                                                              'LEVEL3_UNIT_ID_ZQ01', 'LEVEL3_UNIT_ID_ZQ02', 'LEVEL3_UNIT_ID_ZQ03', 'LEVEL3_UNIT_ID_ZQ04',
                                                              'LEVEL3_UNIT_ID_ZQ05', 'LEVEL3_UNIT_ID_ZQ06', 'LEVEL3_UNIT_ID_ZQ07', 'LEVEL3_UNIT_ID_ZS00',
                                                              'LEVEL3_UNIT_ID_ZS01', 'LEVEL3_UNIT_ID_ZS03', 'LEVEL3_UNIT_ID_ZS04', 'LEVEL3_UNIT_ID_ZT00', 
                                                              'LEVEL3_UNIT_ID_ZT01', 'LEVEL3_UNIT_ID_ZT02', 'LEVEL3_UNIT_ID_ZT03', 'LEVEL3_UNIT_ID_ZT04', 
                                                              'LEVEL3_UNIT_ID_ZT05', 'LEVEL2_UNIT_ID_A000', 'LEVEL2_UNIT_ID_AA30', 'LEVEL2_UNIT_ID_B000', 
                                                              'LEVEL2_UNIT_ID_C000', 'LEVEL2_UNIT_ID_D000', 'LEVEL2_UNIT_ID_E000', 'LEVEL2_UNIT_ID_F000', 
                                                              'LEVEL2_UNIT_ID_G000', 'LEVEL2_UNIT_ID_G100', 'LEVEL2_UNIT_ID_G200', 'LEVEL2_UNIT_ID_GB00', 
                                                              'LEVEL2_UNIT_ID_GC00', 'LEVEL2_UNIT_ID_GD00', 'LEVEL2_UNIT_ID_GE00', 'LEVEL2_UNIT_ID_GF00', 
                                                              'LEVEL2_UNIT_ID_GG00', 'LEVEL2_UNIT_ID_GH00', 'LEVEL2_UNIT_ID_GI00', 'LEVEL2_UNIT_ID_H000', 
                                                              'LEVEL2_UNIT_ID_I000', 'LEVEL2_UNIT_ID_I100', 'LEVEL2_UNIT_ID_I200', 'LEVEL2_UNIT_ID_I300', 
                                                              'LEVEL2_UNIT_ID_J000', 'LEVEL2_UNIT_ID_J100', 'LEVEL2_UNIT_ID_K000', 'LEVEL2_UNIT_ID_L000', 
                                                              'LEVEL2_UNIT_ID_M000', 'LEVEL2_UNIT_ID_N000', 'LEVEL2_UNIT_ID_O000', 'LEVEL2_UNIT_ID_P000', 
                                                              'LEVEL2_UNIT_ID_P200', 'LEVEL2_UNIT_ID_Q000', 'LEVEL2_UNIT_ID_QA00', 'LEVEL2_UNIT_ID_QB00', 
                                                              'LEVEL2_UNIT_ID_QC00', 'LEVEL2_UNIT_ID_QE00', 'LEVEL2_UNIT_ID_QF00', 'LEVEL2_UNIT_ID_R000', 
                                                              'LEVEL2_UNIT_ID_RF00', 'LEVEL2_UNIT_ID_S000', 'LEVEL2_UNIT_ID_SA00', 'LEVEL2_UNIT_ID_SB00',
                                                              'LEVEL2_UNIT_ID_SC00', 'LEVEL2_UNIT_ID_T000', 'LEVEL2_UNIT_ID_U000', 'LEVEL2_UNIT_ID_V000', 
                                                              'LEVEL2_UNIT_ID_V100', 'LEVEL2_UNIT_ID_V200', 'LEVEL2_UNIT_ID_V300', 'LEVEL2_UNIT_ID_V400',
                                                              'LEVEL2_UNIT_ID_V500', 'LEVEL2_UNIT_ID_W000', 'LEVEL2_UNIT_ID_W100', 'LEVEL2_UNIT_ID_W200', 
                                                              'LEVEL2_UNIT_ID_WA00', 'LEVEL2_UNIT_ID_WB00', 'LEVEL2_UNIT_ID_WC00', 'LEVEL2_UNIT_ID_WD00', 
                                                              'LEVEL2_UNIT_ID_WE00', 'LEVEL2_UNIT_ID_WF00', 'LEVEL2_UNIT_ID_WG00', 'LEVEL2_UNIT_ID_WH00', 
                                                              'LEVEL2_UNIT_ID_X000', 'LEVEL2_UNIT_ID_Y000', 'LEVEL2_UNIT_ID_Z000', 'LEVEL2_UNIT_ID_ZA00', 
                                                              'LEVEL2_UNIT_ID_ZE00', 'LEVEL2_UNIT_ID_ZK00', 'LEVEL2_UNIT_ID_ZN00', 'LEVEL2_UNIT_ID_ZP00', 
                                                              'LEVEL2_UNIT_ID_ZQ00', 'LEVEL2_UNIT_ID_ZS00', 'LEVEL2_UNIT_ID_ZT00', 'LEVEL1_UNIT_ID_AA00',
                                                              'LEVEL1_UNIT_ID_G000', 'LEVEL1_UNIT_ID_N000', 'LEVEL1_UNIT_ID_Q000', 'LEVEL1_UNIT_ID_R000',
                                                              'LEVEL1_UNIT_ID_S000', 'LEVEL1_UNIT_ID_V000', 'LEVEL1_UNIT_ID_W000', 'LEVEL1_UNIT_ID_Z000', 
                                                              'interval_year_y', 'promotion_x', 'promotion_y', 'promotion_total', '3year_promotion', '3_5year_promotion',
                                                              '5up_year_promotion', '3year_promotion_new', '3_5year_promotion_new', '5up_year_promotion_new', 'ENTER_DATE_year',
                                                              'ENTER_DATE_month', 'ENTER_DATE_day', 'START_DATE_year', 'START_DATE_month', 'START_DATE_day', 'END_DATE_YEAR', 
                                                              'END_DATE_MONTH', 'END_DATE_DATE', 'TITLE_DATE_year', 'TITLE_DATE_month', 'TITLE_DATE_day',  
                                                              '2008/12', '2009/01', '2009/02', '2009/03', '2009/04', '2009/05', '2009/06', '2009/07', '2009/08', '2009/09',
                                                              '2009/10', '2009/11', '2009/12', '2010/01', '2010/02', '2010/03', '2010/04', '2010/05', '2010/06', '2010/07',
                                                              '2010/08', '2010/09', '2010/10', '2010/11', '2010/12', '2011/01', '2011/02', '2011/03', '2011/04', '2011/05', 
                                                              '2011/06', '2011/07', '2011/08', '2011/09', '2011/10', '2011/11', '2011/12', '2012/01', '2012/02', '2012/03', 
                                                              '2012/04', '2012/05', '2012/06', '2012/07', '2012/08', '2012/09', '2012/10', '2012/11', '2012/12', '2013/01',
                                                              '2013/02', '2013/03', '2013/04', '2013/05', '2013/06', '2013/07', '2013/08', '2013/09', '2013/10', '2013/11', 
                                                              '2013/12', '2014/01', '2014/02', '2014/03', '2014/04', '2014/05', '2014/06', '2014/07', '2014/08', '2014/09', 
                                                              '2014/10', '2014/11', '2014/12', '2015/01', '2015/02', '2015/03', '2015/04', '2015/05', '2015/06', '2015/07', 
                                                              '2015/08', '2015/09', '2015/10', '2015/11', '2015/12', '2016/01', '2016/02', '2016/03', '2016/04', '2016/05', 
                                                              '2016/06', '2016/07', '2016/08', '2016/09', '2016/10', '2016/11', '2016/12', '2017/01', '2017/02', '2017/03',
                                                              '2017/04', '2017/05', '2017/06', '2017/07', '2017/08', '2017/09', '2017/10', '2017/11', '2017/12', '2018/01', 
                                                              '2018/02', '2018/03', '2018/04', '2018/05', '2018/06', '2018/07', '2018/08', '2018/09', '2018/10', '2018/11', 
                                                              '2018/12', '2019/01', '2019/02', '2019/03', '2019/04', '2019/05', '2019/06', '2019/07', '2019/08', '2019/09', 
                                                              '2019/10', '2019/11', '2019/12', '2020/01', '2020/02', '2020/03', '2020/04', '2020/05', '2020/06', '2020/07', 
                                                              '2020/08', '2020/09', '2020/10', '2020/11', '2020/12', '2021/01', '2021/02', '2021/03', '2021/04', '2021/05', 
                                                              '2021/06', '2021/07', '2021/08', '2021/09', '2021/10', '2021/11', '2021/12', '2022/01', '2022/02', '2022/03',
                                                              '2022/04', '2022/05', '2022/06', '2022/07', '2022/08', '2022/09', '2022/10', '2022/11', '2022/12', '2023/01', 
                                                              '2023/02', '2023/03', '2023/04', '2023/05', '2023/06', '2023/07', '2023/08', '2023/09', '2023/10', '2023/11', 
                                                              '2023/12', '2024/01', '2024/02', '2024/03', '2024/04', '2024/05', '2024/06', '2024/07', '2024/08', '2024/09', '2024/10', '2024/11', 'YYYY-NO', 'ABSN_DAY']]
y = df_train[['attraction']]

# 分割數據集，使用stratify參數進行分層抽樣
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,random_state=42,stratify=y)
 
# 建立模型
model = RandomForestClassifier(n_estimators=500,      
# 森林中樹的數量
    max_depth=32,           
# 每棵樹的最大深度
    min_samples_split=15,   
# 內部節點再劃分所需的最小樣本數
    min_samples_leaf=20,    
# 葉子節點所需的最小樣本數
    max_features='sqrt',   
# 每次分裂時考慮的最大特徵數
    bootstrap=True,        
# 是否使用自助法（bootstrap）
    criterion='gini',      
# 分裂質量的測度標準
    random_state=42
# 隨機數生成器的種子
)


model.fit(X_train, y_train)
y_pred = model.predict(X_test)


# In[83]:


y_pred_prob = model.predict_proba(X_test)

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test,y_pred)
cm


# In[85]:


predict_x = df_test[['EMP_NO','EMP_NAME','SEX_FLAG',
# 'ENTER_DATE',
# 'START_DATE',
 'CHANGE_TYPE',
 'EMP_TYPE',
 'EDUCATION',
 'DEPT_ID',
 'TITLE_ID',
 #'TITLE_DATE',
'FUNC_ID', 'FUNC_DATE','JOBGRADE_ID', 'JOBLEVEL_ID', 'GRADE_DATE', 'CHANGE_NO',
'UPD_TIME', 'UNIT_TYPE', 'DEPT_LEVEL', 'EXIST_FLAG','IS_DC_CENTER', 'LEVEL2_IS_DC_CENTER', 'ACTUAL_PARENT_UNIT_ID',
'SLRY_UNIT_ID', 'age', 'interval', 'interval_year_x', 'UNIT_ID_A000','UNIT_ID_A001', 'UNIT_ID_A0B0', 'UNIT_ID_A0C0', 'UNIT_ID_A0M0',
'UNIT_ID_A0T0', 'UNIT_ID_AA30', 'UNIT_ID_AA31', 'UNIT_ID_AA32','UNIT_ID_B0P0', 'UNIT_ID_C000', 'UNIT_ID_C001', 'UNIT_ID_C002', 
'UNIT_ID_C003', 'UNIT_ID_C004', 'UNIT_ID_D000', 'UNIT_ID_D0D1','UNIT_ID_D0D2', 'UNIT_ID_D0G0', 'UNIT_ID_D0J0', 'UNIT_ID_DBP0', 
'UNIT_ID_DCD0', 'UNIT_ID_DCP0', 'UNIT_ID_DFD0', 'UNIT_ID_DFP0','UNIT_ID_DHD0', 'UNIT_ID_DHG0', 'UNIT_ID_DHP0', 'UNIT_ID_DKD0', 
'UNIT_ID_DKP0', 'UNIT_ID_DKP1', 'UNIT_ID_E000', 'UNIT_ID_E0G0','UNIT_ID_E0H0', 'UNIT_ID_E0I0', 'UNIT_ID_E0J0', 'UNIT_ID_E0P0', 
'UNIT_ID_E0Q0', 'UNIT_ID_E0R0', 'UNIT_ID_F000', 'UNIT_ID_F0A0','UNIT_ID_F0F0', 'UNIT_ID_F0T0', 'UNIT_ID_G000', 'UNIT_ID_G100', 
'UNIT_ID_G101', 'UNIT_ID_G102', 'UNIT_ID_G103', 'UNIT_ID_G104','UNIT_ID_G105', 'UNIT_ID_G106', 'UNIT_ID_G200', 'UNIT_ID_G201', 
'UNIT_ID_G202', 'UNIT_ID_G203', 'UNIT_ID_GA01', 'UNIT_ID_GA02','UNIT_ID_GA03', 'UNIT_ID_GB00', 'UNIT_ID_GB01', 'UNIT_ID_GC00', 
'UNIT_ID_GC01', 'UNIT_ID_GC02', 'UNIT_ID_GC03', 'UNIT_ID_GD00','UNIT_ID_GD01', 'UNIT_ID_GD02', 'UNIT_ID_GE01', 'UNIT_ID_GE02', 
'UNIT_ID_GE03', 'UNIT_ID_GF00', 'UNIT_ID_GF01', 'UNIT_ID_GF02','UNIT_ID_GG00', 'UNIT_ID_GG01', 'UNIT_ID_GH00', 'UNIT_ID_GH01', 
'UNIT_ID_GH02', 'UNIT_ID_GI00', 'UNIT_ID_GI01', 'UNIT_ID_GI02','UNIT_ID_GI03', 'UNIT_ID_GI04', 'UNIT_ID_H000', 'UNIT_ID_H0G0', 
'UNIT_ID_H0J0', 'UNIT_ID_HCD0', 'UNIT_ID_HCP0', 'UNIT_ID_I000','UNIT_ID_I0E0', 'UNIT_ID_I0P0', 'UNIT_ID_I0S0', 'UNIT_ID_I100', 
'UNIT_ID_I101', 'UNIT_ID_I102', 'UNIT_ID_I103', 'UNIT_ID_I104','UNIT_ID_I105', 'UNIT_ID_I106', 'UNIT_ID_I200', 'UNIT_ID_I201', 
'UNIT_ID_I202', 'UNIT_ID_I301', 'UNIT_ID_I302', 'UNIT_ID_J000','UNIT_ID_J0J0', 'UNIT_ID_J100', 'UNIT_ID_J101', 'UNIT_ID_J102', 
'UNIT_ID_J103', 'UNIT_ID_J104', 'UNIT_ID_K000', 'UNIT_ID_K0G0','UNIT_ID_K0J0', 'UNIT_ID_KCD1', 'UNIT_ID_KCD2', 'UNIT_ID_KCD3', 
'UNIT_ID_KCP1', 'UNIT_ID_KKD0', 'UNIT_ID_KKP0', 'UNIT_ID_L000','UNIT_ID_L0D1', 'UNIT_ID_L0D2', 'UNIT_ID_L0D3', 'UNIT_ID_L0G0', 
'UNIT_ID_L0J0', 'UNIT_ID_L0P0', 'UNIT_ID_L0P3', 'UNIT_ID_LCD0','UNIT_ID_LCP0', 'UNIT_ID_LFD0', 'UNIT_ID_LFP0', 'UNIT_ID_LKD0', 
'UNIT_ID_LKP0', 'UNIT_ID_LWD1', 'UNIT_ID_M000', 'UNIT_ID_M0A0','UNIT_ID_M0F0', 'UNIT_ID_M0H0', 'UNIT_ID_N000', 'UNIT_ID_O000', 
'UNIT_ID_O0F0', 'UNIT_ID_O0M0', 'UNIT_ID_P000', 'UNIT_ID_P0P0','UNIT_ID_P0T0', 'UNIT_ID_P101', 'UNIT_ID_P102', 'UNIT_ID_P200', 
'UNIT_ID_P201', 'UNIT_ID_P202', 'UNIT_ID_P203', 'UNIT_ID_Q000','UNIT_ID_QA00', 'UNIT_ID_QA01', 'UNIT_ID_QA02', 'UNIT_ID_QA03', 
'UNIT_ID_QB00', 'UNIT_ID_QB01', 'UNIT_ID_QB02', 'UNIT_ID_QC00','UNIT_ID_QC01', 'UNIT_ID_QC02', 'UNIT_ID_QC03', 'UNIT_ID_QD01', 
'UNIT_ID_QD02', 'UNIT_ID_QD03', 'UNIT_ID_QD04', 'UNIT_ID_QD05','UNIT_ID_QD06', 'UNIT_ID_QD07', 'UNIT_ID_QD08', 'UNIT_ID_QE00', 
'UNIT_ID_QE01', 'UNIT_ID_QE02', 'UNIT_ID_QE03', 'UNIT_ID_QE04','UNIT_ID_QE05', 'UNIT_ID_QE06', 'UNIT_ID_QE07', 'UNIT_ID_QE08', 
'UNIT_ID_QE09', 'UNIT_ID_QF00', 'UNIT_ID_QF01', 'UNIT_ID_QF02','UNIT_ID_QF03', 'UNIT_ID_QF04', 'UNIT_ID_QF06', 'UNIT_ID_QF07', 
'UNIT_ID_QK01', 'UNIT_ID_QK02', 'UNIT_ID_QK03', 'UNIT_ID_QK04','UNIT_ID_QK05', 'UNIT_ID_QK06', 'UNIT_ID_QK07', 'UNIT_ID_QL01', 
'UNIT_ID_QL02', 'UNIT_ID_QL04', 'UNIT_ID_QL05', 'UNIT_ID_QL06','UNIT_ID_QL07', 'UNIT_ID_QT01', 'UNIT_ID_QT02', 'UNIT_ID_QT03', 
'UNIT_ID_QT04', 'UNIT_ID_QU01', 'UNIT_ID_QU02', 'UNIT_ID_QU03','UNIT_ID_QU04', 'UNIT_ID_QU05', 'UNIT_ID_QU06', 'UNIT_ID_QU07', 
'UNIT_ID_QU08', 'UNIT_ID_QY01', 'UNIT_ID_QY02', 'UNIT_ID_QY03','UNIT_ID_QY04', 'UNIT_ID_R000', 'UNIT_ID_RF00', 'UNIT_ID_RF01', 
'UNIT_ID_S000', 'UNIT_ID_SA00', 'UNIT_ID_SA01', 'UNIT_ID_SB00','UNIT_ID_SB01', 'UNIT_ID_SC00', 'UNIT_ID_SC01', 'UNIT_ID_SC02', 
'UNIT_ID_T000', 'UNIT_ID_T0G0', 'UNIT_ID_T0J0', 'UNIT_ID_TCD1','UNIT_ID_TCD2', 'UNIT_ID_TCD3', 'UNIT_ID_TCP1', 'UNIT_ID_TKD0', 
'UNIT_ID_TKP0', 'UNIT_ID_U000', 'UNIT_ID_U0D0', 'UNIT_ID_U0G0','UNIT_ID_U0J0', 'UNIT_ID_UCD0', 'UNIT_ID_UCP0', 'UNIT_ID_UCP1', 
'UNIT_ID_UCP2', 'UNIT_ID_UCP3', 'UNIT_ID_UCP4', 'UNIT_ID_UCP5','UNIT_ID_UCP6', 'UNIT_ID_UCP7', 'UNIT_ID_UCP8', 'UNIT_ID_V000', 
'UNIT_ID_V100', 'UNIT_ID_V101', 'UNIT_ID_V102', 'UNIT_ID_V103','UNIT_ID_V104', 'UNIT_ID_V105', 'UNIT_ID_V106', 'UNIT_ID_V200', 
'UNIT_ID_V201', 'UNIT_ID_V300', 'UNIT_ID_V301', 'UNIT_ID_V401','UNIT_ID_V402', 'UNIT_ID_V403', 'UNIT_ID_V404', 'UNIT_ID_V500', 
'UNIT_ID_V501', 'UNIT_ID_V502', 'UNIT_ID_W000', 'UNIT_ID_W100','UNIT_ID_W101', 'UNIT_ID_W102', 'UNIT_ID_W200', 'UNIT_ID_W201', 
'UNIT_ID_W202', 'UNIT_ID_WA00', 'UNIT_ID_WA01', 'UNIT_ID_WA02','UNIT_ID_WA03', 'UNIT_ID_WA04', 'UNIT_ID_WB00', 'UNIT_ID_WB01', 
'UNIT_ID_WC00', 'UNIT_ID_WC01', 'UNIT_ID_WC02', 'UNIT_ID_WD00','UNIT_ID_WD01', 'UNIT_ID_WD02', 'UNIT_ID_WE00', 'UNIT_ID_WE01', 
'UNIT_ID_WF00', 'UNIT_ID_WF01', 'UNIT_ID_WF02', 'UNIT_ID_WF03','UNIT_ID_WF04', 'UNIT_ID_WG00', 'UNIT_ID_WG01', 'UNIT_ID_WG02', 
'UNIT_ID_WH00', 'UNIT_ID_WH01', 'UNIT_ID_WH02', 'UNIT_ID_WH03','UNIT_ID_X000', 'UNIT_ID_X001', 'UNIT_ID_X0F0', 'UNIT_ID_Y000', 
'UNIT_ID_Y0D0', 'UNIT_ID_Y0G0', 'UNIT_ID_Y0J0', 'UNIT_ID_YCD0','UNIT_ID_YCP0', 'UNIT_ID_YCP1', 'UNIT_ID_YKD0', 'UNIT_ID_YKP0', 
'UNIT_ID_Z000', 'UNIT_ID_ZA01', 'UNIT_ID_ZA02', 'UNIT_ID_ZA03','UNIT_ID_ZA04', 'UNIT_ID_ZD01', 'UNIT_ID_ZD02', 'UNIT_ID_ZE00', 
'UNIT_ID_ZE01', 'UNIT_ID_ZF00', 'UNIT_ID_ZF01', 'UNIT_ID_ZH01','UNIT_ID_ZH02', 'UNIT_ID_ZI01', 'UNIT_ID_ZI02', 'UNIT_ID_ZK00', 
'UNIT_ID_ZK01', 'UNIT_ID_ZK02', 'UNIT_ID_ZK03', 'UNIT_ID_ZK04','UNIT_ID_ZK05', 'UNIT_ID_ZL01', 'UNIT_ID_ZL02', 'UNIT_ID_ZL03', 
'UNIT_ID_ZL04', 'UNIT_ID_ZL05', 'UNIT_ID_ZL06', 'UNIT_ID_ZL07','UNIT_ID_ZL08', 'UNIT_ID_ZL09', 'UNIT_ID_ZL10', 'UNIT_ID_ZL11', 
'UNIT_ID_ZL12', 'UNIT_ID_ZL13', 'UNIT_ID_ZL14', 'UNIT_ID_ZL15','UNIT_ID_ZL16', 'UNIT_ID_ZL17', 'UNIT_ID_ZL18', 'UNIT_ID_ZL19', 
'UNIT_ID_ZL22', 'UNIT_ID_ZL23', 'UNIT_ID_ZL24', 'UNIT_ID_ZL25','UNIT_ID_ZL26', 'UNIT_ID_ZL28', 'UNIT_ID_ZMF0', 'UNIT_ID_ZN00', 
'UNIT_ID_ZN01', 'UNIT_ID_ZP00', 'UNIT_ID_ZP01', 'UNIT_ID_ZP02','UNIT_ID_ZP03', 'UNIT_ID_ZP05', 'UNIT_ID_ZQ00', 'UNIT_ID_ZQ01', 
'UNIT_ID_ZQ02', 'UNIT_ID_ZQ03', 'UNIT_ID_ZQ04', 'UNIT_ID_ZQ05','UNIT_ID_ZQ06', 'UNIT_ID_ZQ07', 'UNIT_ID_ZS00', 'UNIT_ID_ZS01', 
'UNIT_ID_ZS03', 'UNIT_ID_ZS04', 'UNIT_ID_ZT00', 'UNIT_ID_ZT01','UNIT_ID_ZT02', 'UNIT_ID_ZT03', 'UNIT_ID_ZT04', 'UNIT_ID_ZT05', 
'PARENT_UNIT_ID_A000', 'PARENT_UNIT_ID_AA30', 'PARENT_UNIT_ID_B000','PARENT_UNIT_ID_C000', 'PARENT_UNIT_ID_D000', 'PARENT_UNIT_ID_E000', 
'PARENT_UNIT_ID_F000', 'PARENT_UNIT_ID_G000', 'PARENT_UNIT_ID_G100','PARENT_UNIT_ID_G200', 'PARENT_UNIT_ID_GB00', 'PARENT_UNIT_ID_GC00', 
'PARENT_UNIT_ID_GD00', 'PARENT_UNIT_ID_GE00', 'PARENT_UNIT_ID_GF00','PARENT_UNIT_ID_GG00', 'PARENT_UNIT_ID_GH00', 'PARENT_UNIT_ID_GI00', 
'PARENT_UNIT_ID_H000', 'PARENT_UNIT_ID_I000', 'PARENT_UNIT_ID_I100','PARENT_UNIT_ID_I200', 'PARENT_UNIT_ID_I300', 'PARENT_UNIT_ID_J000', 
'PARENT_UNIT_ID_J100', 'PARENT_UNIT_ID_K000', 'PARENT_UNIT_ID_L000','PARENT_UNIT_ID_M000', 'PARENT_UNIT_ID_N000', 'PARENT_UNIT_ID_O000', 
'PARENT_UNIT_ID_P000', 'PARENT_UNIT_ID_P200', 'PARENT_UNIT_ID_Q000','PARENT_UNIT_ID_QA00', 'PARENT_UNIT_ID_QB00', 'PARENT_UNIT_ID_QC00', 
'PARENT_UNIT_ID_QE00', 'PARENT_UNIT_ID_QF00', 'PARENT_UNIT_ID_R000','PARENT_UNIT_ID_RF00', 'PARENT_UNIT_ID_S000', 'PARENT_UNIT_ID_SA00', 
'PARENT_UNIT_ID_SB00', 'PARENT_UNIT_ID_SC00', 'PARENT_UNIT_ID_T000','PARENT_UNIT_ID_U000', 'PARENT_UNIT_ID_V000', 'PARENT_UNIT_ID_V100', 
'PARENT_UNIT_ID_V200', 'PARENT_UNIT_ID_V300', 'PARENT_UNIT_ID_V400','PARENT_UNIT_ID_V500', 'PARENT_UNIT_ID_W000', 'PARENT_UNIT_ID_W100', 
'PARENT_UNIT_ID_W200', 'PARENT_UNIT_ID_WA00', 'PARENT_UNIT_ID_WB00','PARENT_UNIT_ID_WC00', 'PARENT_UNIT_ID_WD00', 'PARENT_UNIT_ID_WE00', 
'PARENT_UNIT_ID_WF00', 'PARENT_UNIT_ID_WG00', 'PARENT_UNIT_ID_WH00','PARENT_UNIT_ID_X000', 'PARENT_UNIT_ID_Y000', 'PARENT_UNIT_ID_Z000', 
'PARENT_UNIT_ID_ZA00', 'PARENT_UNIT_ID_ZE00', 'PARENT_UNIT_ID_ZK00','PARENT_UNIT_ID_ZN00', 'PARENT_UNIT_ID_ZP00', 'PARENT_UNIT_ID_ZQ00', 
'PARENT_UNIT_ID_ZS00', 'PARENT_UNIT_ID_ZT00', 'LEVEL3_UNIT_ID_A000','LEVEL3_UNIT_ID_A001', 'LEVEL3_UNIT_ID_A0B0', 'LEVEL3_UNIT_ID_A0C0',
'LEVEL3_UNIT_ID_A0M0', 'LEVEL3_UNIT_ID_A0T0', 'LEVEL3_UNIT_ID_AA30','LEVEL3_UNIT_ID_AA31', 'LEVEL3_UNIT_ID_AA32', 'LEVEL3_UNIT_ID_B0P0', 
'LEVEL3_UNIT_ID_C000', 'LEVEL3_UNIT_ID_C001', 'LEVEL3_UNIT_ID_C002','LEVEL3_UNIT_ID_C003', 'LEVEL3_UNIT_ID_C004', 'LEVEL3_UNIT_ID_D000', 
'LEVEL3_UNIT_ID_D0D1', 'LEVEL3_UNIT_ID_D0D2', 'LEVEL3_UNIT_ID_D0G0','LEVEL3_UNIT_ID_D0J0', 'LEVEL3_UNIT_ID_DBP0', 'LEVEL3_UNIT_ID_DCD0', 
'LEVEL3_UNIT_ID_DCP0', 'LEVEL3_UNIT_ID_DFD0', 'LEVEL3_UNIT_ID_DFP0','LEVEL3_UNIT_ID_DHD0', 'LEVEL3_UNIT_ID_DHG0', 'LEVEL3_UNIT_ID_DHP0', 
'LEVEL3_UNIT_ID_DKD0', 'LEVEL3_UNIT_ID_DKP0', 'LEVEL3_UNIT_ID_DKP1','LEVEL3_UNIT_ID_E000', 'LEVEL3_UNIT_ID_E0G0', 'LEVEL3_UNIT_ID_E0H0', 
'LEVEL3_UNIT_ID_E0I0', 'LEVEL3_UNIT_ID_E0J0', 'LEVEL3_UNIT_ID_E0P0','LEVEL3_UNIT_ID_E0Q0', 'LEVEL3_UNIT_ID_E0R0', 'LEVEL3_UNIT_ID_F000', 
'LEVEL3_UNIT_ID_F0A0', 'LEVEL3_UNIT_ID_F0F0', 'LEVEL3_UNIT_ID_F0T0','LEVEL3_UNIT_ID_G000', 'LEVEL3_UNIT_ID_G100', 'LEVEL3_UNIT_ID_G101', 
'LEVEL3_UNIT_ID_G102', 'LEVEL3_UNIT_ID_G103', 'LEVEL3_UNIT_ID_G104','LEVEL3_UNIT_ID_G105', 'LEVEL3_UNIT_ID_G106', 'LEVEL3_UNIT_ID_G200', 
'LEVEL3_UNIT_ID_G201', 'LEVEL3_UNIT_ID_G202', 'LEVEL3_UNIT_ID_G203','LEVEL3_UNIT_ID_GA01', 'LEVEL3_UNIT_ID_GA02', 'LEVEL3_UNIT_ID_GA03', 
'LEVEL3_UNIT_ID_GB00', 'LEVEL3_UNIT_ID_GB01', 'LEVEL3_UNIT_ID_GC00','LEVEL3_UNIT_ID_GC01', 'LEVEL3_UNIT_ID_GC02', 'LEVEL3_UNIT_ID_GC03', 
'LEVEL3_UNIT_ID_GD00', 'LEVEL3_UNIT_ID_GD01', 'LEVEL3_UNIT_ID_GD02', 'LEVEL3_UNIT_ID_GE01', 'LEVEL3_UNIT_ID_GE02', 'LEVEL3_UNIT_ID_GE03', 
'LEVEL3_UNIT_ID_GF00', 'LEVEL3_UNIT_ID_GF01', 'LEVEL3_UNIT_ID_GF02', 'LEVEL3_UNIT_ID_GG00', 'LEVEL3_UNIT_ID_GG01', 'LEVEL3_UNIT_ID_GH00', 
'LEVEL3_UNIT_ID_GH01', 'LEVEL3_UNIT_ID_GH02', 'LEVEL3_UNIT_ID_GI00', 'LEVEL3_UNIT_ID_GI01', 'LEVEL3_UNIT_ID_GI02', 'LEVEL3_UNIT_ID_GI03', 
'LEVEL3_UNIT_ID_GI04', 'LEVEL3_UNIT_ID_H000', 'LEVEL3_UNIT_ID_H0G0', 'LEVEL3_UNIT_ID_H0J0', 'LEVEL3_UNIT_ID_HCD0', 'LEVEL3_UNIT_ID_HCP0', 
'LEVEL3_UNIT_ID_I000', 'LEVEL3_UNIT_ID_I0E0', 'LEVEL3_UNIT_ID_I0P0', 'LEVEL3_UNIT_ID_I0S0', 'LEVEL3_UNIT_ID_I100', 'LEVEL3_UNIT_ID_I101', 
'LEVEL3_UNIT_ID_I102', 'LEVEL3_UNIT_ID_I103', 'LEVEL3_UNIT_ID_I104', 'LEVEL3_UNIT_ID_I105', 'LEVEL3_UNIT_ID_I106', 'LEVEL3_UNIT_ID_I200', 
'LEVEL3_UNIT_ID_I201', 'LEVEL3_UNIT_ID_I202', 'LEVEL3_UNIT_ID_I301', 'LEVEL3_UNIT_ID_I302', 'LEVEL3_UNIT_ID_J000', 'LEVEL3_UNIT_ID_J0J0', 
'LEVEL3_UNIT_ID_J100', 'LEVEL3_UNIT_ID_J101', 'LEVEL3_UNIT_ID_J102', 'LEVEL3_UNIT_ID_J103', 'LEVEL3_UNIT_ID_J104', 'LEVEL3_UNIT_ID_K000', 
'LEVEL3_UNIT_ID_K0G0', 'LEVEL3_UNIT_ID_K0J0', 'LEVEL3_UNIT_ID_KCD1', 'LEVEL3_UNIT_ID_KCD2', 'LEVEL3_UNIT_ID_KCD3', 'LEVEL3_UNIT_ID_KCP1', 
'LEVEL3_UNIT_ID_KKD0', 'LEVEL3_UNIT_ID_KKP0', 'LEVEL3_UNIT_ID_L000', 'LEVEL3_UNIT_ID_L0D1', 'LEVEL3_UNIT_ID_L0D2', 'LEVEL3_UNIT_ID_L0D3', 
'LEVEL3_UNIT_ID_L0G0', 'LEVEL3_UNIT_ID_L0J0', 'LEVEL3_UNIT_ID_L0P0', 'LEVEL3_UNIT_ID_L0P3', 'LEVEL3_UNIT_ID_LCD0', 'LEVEL3_UNIT_ID_LCP0', 
'LEVEL3_UNIT_ID_LFD0', 'LEVEL3_UNIT_ID_LFP0', 'LEVEL3_UNIT_ID_LKD0','LEVEL3_UNIT_ID_LKP0', 'LEVEL3_UNIT_ID_LWD1', 'LEVEL3_UNIT_ID_M000', 
'LEVEL3_UNIT_ID_M0A0', 'LEVEL3_UNIT_ID_M0F0', 'LEVEL3_UNIT_ID_M0H0','LEVEL3_UNIT_ID_N000', 'LEVEL3_UNIT_ID_O000', 'LEVEL3_UNIT_ID_O0F0', 
'LEVEL3_UNIT_ID_O0M0', 'LEVEL3_UNIT_ID_P000', 'LEVEL3_UNIT_ID_P0P0','LEVEL3_UNIT_ID_P0T0', 'LEVEL3_UNIT_ID_P101', 'LEVEL3_UNIT_ID_P102', 
'LEVEL3_UNIT_ID_P200', 'LEVEL3_UNIT_ID_P201', 'LEVEL3_UNIT_ID_P202','LEVEL3_UNIT_ID_P203', 'LEVEL3_UNIT_ID_Q000', 'LEVEL3_UNIT_ID_QA00', 
'LEVEL3_UNIT_ID_QA01', 'LEVEL3_UNIT_ID_QA02', 'LEVEL3_UNIT_ID_QA03','LEVEL3_UNIT_ID_QB00', 'LEVEL3_UNIT_ID_QB01', 'LEVEL3_UNIT_ID_QB02', 
'LEVEL3_UNIT_ID_QC00', 'LEVEL3_UNIT_ID_QC01', 'LEVEL3_UNIT_ID_QC02','LEVEL3_UNIT_ID_QC03', 'LEVEL3_UNIT_ID_QD01', 'LEVEL3_UNIT_ID_QD02', 
'LEVEL3_UNIT_ID_QD03', 'LEVEL3_UNIT_ID_QD04', 'LEVEL3_UNIT_ID_QD05','LEVEL3_UNIT_ID_QD06', 'LEVEL3_UNIT_ID_QD07', 'LEVEL3_UNIT_ID_QD08', 
'LEVEL3_UNIT_ID_QE00', 'LEVEL3_UNIT_ID_QE01', 'LEVEL3_UNIT_ID_QE02','LEVEL3_UNIT_ID_QE03', 'LEVEL3_UNIT_ID_QE04', 'LEVEL3_UNIT_ID_QE05', 
'LEVEL3_UNIT_ID_QE06', 'LEVEL3_UNIT_ID_QE07', 'LEVEL3_UNIT_ID_QE08','LEVEL3_UNIT_ID_QE09', 'LEVEL3_UNIT_ID_QF00', 'LEVEL3_UNIT_ID_QF01', 
'LEVEL3_UNIT_ID_QF02', 'LEVEL3_UNIT_ID_QF03', 'LEVEL3_UNIT_ID_QF04','LEVEL3_UNIT_ID_QF06', 'LEVEL3_UNIT_ID_QF07', 'LEVEL3_UNIT_ID_QK01', 
'LEVEL3_UNIT_ID_QK02', 'LEVEL3_UNIT_ID_QK03', 'LEVEL3_UNIT_ID_QK04','LEVEL3_UNIT_ID_QK05', 'LEVEL3_UNIT_ID_QK06', 'LEVEL3_UNIT_ID_QK07', 
'LEVEL3_UNIT_ID_QL01', 'LEVEL3_UNIT_ID_QL02', 'LEVEL3_UNIT_ID_QL04','LEVEL3_UNIT_ID_QL05', 'LEVEL3_UNIT_ID_QL06', 'LEVEL3_UNIT_ID_QL07', 
'LEVEL3_UNIT_ID_QT01', 'LEVEL3_UNIT_ID_QT02', 'LEVEL3_UNIT_ID_QT03','LEVEL3_UNIT_ID_QT04', 'LEVEL3_UNIT_ID_QU01', 'LEVEL3_UNIT_ID_QU02', 
'LEVEL3_UNIT_ID_QU03', 'LEVEL3_UNIT_ID_QU04', 'LEVEL3_UNIT_ID_QU05','LEVEL3_UNIT_ID_QU06', 'LEVEL3_UNIT_ID_QU07', 'LEVEL3_UNIT_ID_QU08', 
'LEVEL3_UNIT_ID_QY01', 'LEVEL3_UNIT_ID_QY02', 'LEVEL3_UNIT_ID_QY03','LEVEL3_UNIT_ID_QY04', 'LEVEL3_UNIT_ID_R000', 'LEVEL3_UNIT_ID_RF00', 
'LEVEL3_UNIT_ID_RF01', 'LEVEL3_UNIT_ID_S000', 'LEVEL3_UNIT_ID_SA00','LEVEL3_UNIT_ID_SA01', 'LEVEL3_UNIT_ID_SB00', 'LEVEL3_UNIT_ID_SB01', 
'LEVEL3_UNIT_ID_SC00', 'LEVEL3_UNIT_ID_SC01', 'LEVEL3_UNIT_ID_SC02','LEVEL3_UNIT_ID_T000', 'LEVEL3_UNIT_ID_T0G0', 'LEVEL3_UNIT_ID_T0J0', 
'LEVEL3_UNIT_ID_TCD1', 'LEVEL3_UNIT_ID_TCD2', 'LEVEL3_UNIT_ID_TCD3','LEVEL3_UNIT_ID_TCP1', 'LEVEL3_UNIT_ID_TKD0', 'LEVEL3_UNIT_ID_TKP0', 
'LEVEL3_UNIT_ID_U000', 'LEVEL3_UNIT_ID_U0D0', 'LEVEL3_UNIT_ID_U0G0','LEVEL3_UNIT_ID_U0J0', 'LEVEL3_UNIT_ID_UCD0', 'LEVEL3_UNIT_ID_UCP0', 
'LEVEL3_UNIT_ID_UCP1', 'LEVEL3_UNIT_ID_UCP2', 'LEVEL3_UNIT_ID_UCP3','LEVEL3_UNIT_ID_UCP4', 'LEVEL3_UNIT_ID_UCP5', 'LEVEL3_UNIT_ID_UCP6', 
'LEVEL3_UNIT_ID_UCP7', 'LEVEL3_UNIT_ID_UCP8', 'LEVEL3_UNIT_ID_V000', 'LEVEL3_UNIT_ID_V100', 'LEVEL3_UNIT_ID_V101', 'LEVEL3_UNIT_ID_V102', 
'LEVEL3_UNIT_ID_V103', 'LEVEL3_UNIT_ID_V104', 'LEVEL3_UNIT_ID_V105', 'LEVEL3_UNIT_ID_V106', 'LEVEL3_UNIT_ID_V200', 'LEVEL3_UNIT_ID_V201', 
'LEVEL3_UNIT_ID_V300', 'LEVEL3_UNIT_ID_V301', 'LEVEL3_UNIT_ID_V401', 'LEVEL3_UNIT_ID_V402', 'LEVEL3_UNIT_ID_V403', 'LEVEL3_UNIT_ID_V404', 
'LEVEL3_UNIT_ID_V500', 'LEVEL3_UNIT_ID_V501', 'LEVEL3_UNIT_ID_V502', 'LEVEL3_UNIT_ID_W000', 'LEVEL3_UNIT_ID_W100', 'LEVEL3_UNIT_ID_W101', 
'LEVEL3_UNIT_ID_W102', 'LEVEL3_UNIT_ID_W200', 'LEVEL3_UNIT_ID_W201','LEVEL3_UNIT_ID_W202', 'LEVEL3_UNIT_ID_WA00', 'LEVEL3_UNIT_ID_WA01', 
'LEVEL3_UNIT_ID_WA02', 'LEVEL3_UNIT_ID_WA03', 'LEVEL3_UNIT_ID_WA04', 'LEVEL3_UNIT_ID_WB00', 'LEVEL3_UNIT_ID_WB01', 'LEVEL3_UNIT_ID_WC00',
'LEVEL3_UNIT_ID_WC01', 'LEVEL3_UNIT_ID_WC02', 'LEVEL3_UNIT_ID_WD00','LEVEL3_UNIT_ID_WD01', 'LEVEL3_UNIT_ID_WD02', 'LEVEL3_UNIT_ID_WE00', 
'LEVEL3_UNIT_ID_WE01', 'LEVEL3_UNIT_ID_WF00', 'LEVEL3_UNIT_ID_WF01','LEVEL3_UNIT_ID_WF02', 'LEVEL3_UNIT_ID_WF03', 'LEVEL3_UNIT_ID_WF04', 
'LEVEL3_UNIT_ID_WG00', 'LEVEL3_UNIT_ID_WG01', 'LEVEL3_UNIT_ID_WG02','LEVEL3_UNIT_ID_WH00', 'LEVEL3_UNIT_ID_WH01', 'LEVEL3_UNIT_ID_WH02',
'LEVEL3_UNIT_ID_WH03', 'LEVEL3_UNIT_ID_X000', 'LEVEL3_UNIT_ID_X001','LEVEL3_UNIT_ID_X0F0', 'LEVEL3_UNIT_ID_Y000', 'LEVEL3_UNIT_ID_Y0D0', 
'LEVEL3_UNIT_ID_Y0G0', 'LEVEL3_UNIT_ID_Y0J0', 'LEVEL3_UNIT_ID_YCD0','LEVEL3_UNIT_ID_YCP0', 'LEVEL3_UNIT_ID_YCP1', 'LEVEL3_UNIT_ID_YKD0', 
'LEVEL3_UNIT_ID_YKP0', 'LEVEL3_UNIT_ID_Z000', 'LEVEL3_UNIT_ID_ZA01', 'LEVEL3_UNIT_ID_ZA02', 'LEVEL3_UNIT_ID_ZA03', 'LEVEL3_UNIT_ID_ZA04', 
'LEVEL3_UNIT_ID_ZD01', 'LEVEL3_UNIT_ID_ZD02', 'LEVEL3_UNIT_ID_ZE00','LEVEL3_UNIT_ID_ZE01', 'LEVEL3_UNIT_ID_ZF00', 'LEVEL3_UNIT_ID_ZF01', 
                                                              'LEVEL3_UNIT_ID_ZH01', 'LEVEL3_UNIT_ID_ZH02', 'LEVEL3_UNIT_ID_ZI01', 'LEVEL3_UNIT_ID_ZI02', 
                                                              'LEVEL3_UNIT_ID_ZK00', 'LEVEL3_UNIT_ID_ZK01', 'LEVEL3_UNIT_ID_ZK02', 'LEVEL3_UNIT_ID_ZK03', 
                                                              'LEVEL3_UNIT_ID_ZK04', 'LEVEL3_UNIT_ID_ZK05', 'LEVEL3_UNIT_ID_ZL01', 'LEVEL3_UNIT_ID_ZL02', 
                                                              'LEVEL3_UNIT_ID_ZL03', 'LEVEL3_UNIT_ID_ZL04', 'LEVEL3_UNIT_ID_ZL05', 'LEVEL3_UNIT_ID_ZL06', 
                                                              'LEVEL3_UNIT_ID_ZL07', 'LEVEL3_UNIT_ID_ZL08', 'LEVEL3_UNIT_ID_ZL09', 'LEVEL3_UNIT_ID_ZL10', 
                                                              'LEVEL3_UNIT_ID_ZL11', 'LEVEL3_UNIT_ID_ZL12', 'LEVEL3_UNIT_ID_ZL13', 'LEVEL3_UNIT_ID_ZL14', 
                                                              'LEVEL3_UNIT_ID_ZL15', 'LEVEL3_UNIT_ID_ZL16', 'LEVEL3_UNIT_ID_ZL17', 'LEVEL3_UNIT_ID_ZL18', 
                                                              'LEVEL3_UNIT_ID_ZL19', 'LEVEL3_UNIT_ID_ZL22', 'LEVEL3_UNIT_ID_ZL23', 'LEVEL3_UNIT_ID_ZL24', 
                                                              'LEVEL3_UNIT_ID_ZL25', 'LEVEL3_UNIT_ID_ZL26', 'LEVEL3_UNIT_ID_ZL28', 'LEVEL3_UNIT_ID_ZMF0', 
                                                              'LEVEL3_UNIT_ID_ZN00', 'LEVEL3_UNIT_ID_ZN01', 'LEVEL3_UNIT_ID_ZP00', 'LEVEL3_UNIT_ID_ZP01', 
                                                              'LEVEL3_UNIT_ID_ZP02', 'LEVEL3_UNIT_ID_ZP03', 'LEVEL3_UNIT_ID_ZP05', 'LEVEL3_UNIT_ID_ZQ00', 
                                                              'LEVEL3_UNIT_ID_ZQ01', 'LEVEL3_UNIT_ID_ZQ02', 'LEVEL3_UNIT_ID_ZQ03', 'LEVEL3_UNIT_ID_ZQ04',
                                                              'LEVEL3_UNIT_ID_ZQ05', 'LEVEL3_UNIT_ID_ZQ06', 'LEVEL3_UNIT_ID_ZQ07', 'LEVEL3_UNIT_ID_ZS00',
                                                              'LEVEL3_UNIT_ID_ZS01', 'LEVEL3_UNIT_ID_ZS03', 'LEVEL3_UNIT_ID_ZS04', 'LEVEL3_UNIT_ID_ZT00', 
                                                              'LEVEL3_UNIT_ID_ZT01', 'LEVEL3_UNIT_ID_ZT02', 'LEVEL3_UNIT_ID_ZT03', 'LEVEL3_UNIT_ID_ZT04', 
                                                              'LEVEL3_UNIT_ID_ZT05', 'LEVEL2_UNIT_ID_A000', 'LEVEL2_UNIT_ID_AA30', 'LEVEL2_UNIT_ID_B000', 
                                                              'LEVEL2_UNIT_ID_C000', 'LEVEL2_UNIT_ID_D000', 'LEVEL2_UNIT_ID_E000', 'LEVEL2_UNIT_ID_F000', 
                                                              'LEVEL2_UNIT_ID_G000', 'LEVEL2_UNIT_ID_G100', 'LEVEL2_UNIT_ID_G200', 'LEVEL2_UNIT_ID_GB00', 
                                                              'LEVEL2_UNIT_ID_GC00', 'LEVEL2_UNIT_ID_GD00', 'LEVEL2_UNIT_ID_GE00', 'LEVEL2_UNIT_ID_GF00', 
                                                              'LEVEL2_UNIT_ID_GG00', 'LEVEL2_UNIT_ID_GH00', 'LEVEL2_UNIT_ID_GI00', 'LEVEL2_UNIT_ID_H000', 
                                                              'LEVEL2_UNIT_ID_I000', 'LEVEL2_UNIT_ID_I100', 'LEVEL2_UNIT_ID_I200', 'LEVEL2_UNIT_ID_I300', 
                                                              'LEVEL2_UNIT_ID_J000', 'LEVEL2_UNIT_ID_J100', 'LEVEL2_UNIT_ID_K000', 'LEVEL2_UNIT_ID_L000', 
                                                              'LEVEL2_UNIT_ID_M000', 'LEVEL2_UNIT_ID_N000', 'LEVEL2_UNIT_ID_O000', 'LEVEL2_UNIT_ID_P000', 
                                                              'LEVEL2_UNIT_ID_P200', 'LEVEL2_UNIT_ID_Q000', 'LEVEL2_UNIT_ID_QA00', 'LEVEL2_UNIT_ID_QB00', 
                                                              'LEVEL2_UNIT_ID_QC00', 'LEVEL2_UNIT_ID_QE00', 'LEVEL2_UNIT_ID_QF00', 'LEVEL2_UNIT_ID_R000', 
                                                              'LEVEL2_UNIT_ID_RF00', 'LEVEL2_UNIT_ID_S000', 'LEVEL2_UNIT_ID_SA00', 'LEVEL2_UNIT_ID_SB00',
                                                              'LEVEL2_UNIT_ID_SC00', 'LEVEL2_UNIT_ID_T000', 'LEVEL2_UNIT_ID_U000', 'LEVEL2_UNIT_ID_V000', 
                                                              'LEVEL2_UNIT_ID_V100', 'LEVEL2_UNIT_ID_V200', 'LEVEL2_UNIT_ID_V300', 'LEVEL2_UNIT_ID_V400',
                                                              'LEVEL2_UNIT_ID_V500', 'LEVEL2_UNIT_ID_W000', 'LEVEL2_UNIT_ID_W100', 'LEVEL2_UNIT_ID_W200', 
                                                              'LEVEL2_UNIT_ID_WA00', 'LEVEL2_UNIT_ID_WB00', 'LEVEL2_UNIT_ID_WC00', 'LEVEL2_UNIT_ID_WD00', 
                                                              'LEVEL2_UNIT_ID_WE00', 'LEVEL2_UNIT_ID_WF00', 'LEVEL2_UNIT_ID_WG00', 'LEVEL2_UNIT_ID_WH00', 
                                                              'LEVEL2_UNIT_ID_X000', 'LEVEL2_UNIT_ID_Y000', 'LEVEL2_UNIT_ID_Z000', 'LEVEL2_UNIT_ID_ZA00', 
                                                              'LEVEL2_UNIT_ID_ZE00', 'LEVEL2_UNIT_ID_ZK00', 'LEVEL2_UNIT_ID_ZN00', 'LEVEL2_UNIT_ID_ZP00', 
                                                              'LEVEL2_UNIT_ID_ZQ00', 'LEVEL2_UNIT_ID_ZS00', 'LEVEL2_UNIT_ID_ZT00', 'LEVEL1_UNIT_ID_AA00',
                                                              'LEVEL1_UNIT_ID_G000', 'LEVEL1_UNIT_ID_N000', 'LEVEL1_UNIT_ID_Q000', 'LEVEL1_UNIT_ID_R000',
                                                              'LEVEL1_UNIT_ID_S000', 'LEVEL1_UNIT_ID_V000', 'LEVEL1_UNIT_ID_W000', 'LEVEL1_UNIT_ID_Z000', 
                                                              'interval_year_y', 'promotion_x', 'promotion_y', 'promotion_total', '3year_promotion', '3_5year_promotion',
                                                              '5up_year_promotion', '3year_promotion_new', '3_5year_promotion_new', '5up_year_promotion_new', 'ENTER_DATE_year',
                                                              'ENTER_DATE_month', 'ENTER_DATE_day', 'START_DATE_year', 'START_DATE_month', 'START_DATE_day', 'END_DATE_YEAR', 
                                                              'END_DATE_MONTH', 'END_DATE_DATE', 'TITLE_DATE_year', 'TITLE_DATE_month', 'TITLE_DATE_day',  
                                                              '2008/12', '2009/01', '2009/02', '2009/03', '2009/04', '2009/05', '2009/06', '2009/07', '2009/08', '2009/09',
                                                              '2009/10', '2009/11', '2009/12', '2010/01', '2010/02', '2010/03', '2010/04', '2010/05', '2010/06', '2010/07',
                                                              '2010/08', '2010/09', '2010/10', '2010/11', '2010/12', '2011/01', '2011/02', '2011/03', '2011/04', '2011/05', 
                                                              '2011/06', '2011/07', '2011/08', '2011/09', '2011/10', '2011/11', '2011/12', '2012/01', '2012/02', '2012/03', 
                                                              '2012/04', '2012/05', '2012/06', '2012/07', '2012/08', '2012/09', '2012/10', '2012/11', '2012/12', '2013/01',
                                                              '2013/02', '2013/03', '2013/04', '2013/05', '2013/06', '2013/07', '2013/08', '2013/09', '2013/10', '2013/11', 
                                                              '2013/12', '2014/01', '2014/02', '2014/03', '2014/04', '2014/05', '2014/06', '2014/07', '2014/08', '2014/09', 
                                                              '2014/10', '2014/11', '2014/12', '2015/01', '2015/02', '2015/03', '2015/04', '2015/05', '2015/06', '2015/07', 
                                                              '2015/08', '2015/09', '2015/10', '2015/11', '2015/12', '2016/01', '2016/02', '2016/03', '2016/04', '2016/05', 
                                                              '2016/06', '2016/07', '2016/08', '2016/09', '2016/10', '2016/11', '2016/12', '2017/01', '2017/02', '2017/03',
                                                              '2017/04', '2017/05', '2017/06', '2017/07', '2017/08', '2017/09', '2017/10', '2017/11', '2017/12', '2018/01', 
                                                              '2018/02', '2018/03', '2018/04', '2018/05', '2018/06', '2018/07', '2018/08', '2018/09', '2018/10', '2018/11', 
                                                              '2018/12', '2019/01', '2019/02', '2019/03', '2019/04', '2019/05', '2019/06', '2019/07', '2019/08', '2019/09', 
                                                              '2019/10', '2019/11', '2019/12', '2020/01', '2020/02', '2020/03', '2020/04', '2020/05', '2020/06', '2020/07', 
                                                              '2020/08', '2020/09', '2020/10', '2020/11', '2020/12', '2021/01', '2021/02', '2021/03', '2021/04', '2021/05', 
                                                              '2021/06', '2021/07', '2021/08', '2021/09', '2021/10', '2021/11', '2021/12', '2022/01', '2022/02', '2022/03',
                                                              '2022/04', '2022/05', '2022/06', '2022/07', '2022/08', '2022/09', '2022/10', '2022/11', '2022/12', '2023/01', 
                                                              '2023/02', '2023/03', '2023/04', '2023/05', '2023/06', '2023/07', '2023/08', '2023/09', '2023/10', '2023/11', 
                                                              '2023/12', '2024/01', '2024/02', '2024/03', '2024/04', '2024/05', '2024/06', '2024/07', '2024/08', '2024/09', '2024/10', '2024/11', 'YYYY-NO', 'ABSN_DAY']]
predict_y = df_test[['attraction']]

real_pred_y = model.predict(predict_x)
read_pred_y_prob = model.predict_proba(predict_x)[:,1]

real_pred_cm = confusion_matrix(real_pred_y,predict_y)
print (real_pred_cm)
print (read_pred_y_prob)
real_pred_y
df_rf_pred = pd.DataFrame(real_pred_y,columns=['prediction_prob_class'])
df_rf_prob = pd.DataFrame(read_pred_y_prob,columns=['prediction_prob'])
df_test_rest_index = df_test.reset_index()
df_to_boss = pd.concat([df_test_rest_index,df_rf_pred,df_rf_prob],axis=1)
df_to_boss.to_excel('makeyourbosshappy_rf.xlsx')


# In[86]:


import lightgbm as lgb
from sklearn.model_selection import train_test_split

# 分割數據集，使用 stratify 進行分層抽樣
#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)

# 建立 LightGBM 的 Dataset
train_data = lgb.Dataset(X_train, label=y_train)
test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

# LightGBM 參數設置
params = {
        'boosting_type': 'gbdt',  # 设置提升类型
        'objective': 'binary',  # 目标函数
        #'device':"gpu",
        #'max_bin':128,
       #'min_data_in_leaf':8,
        'feature_fraction': 0.9, 
       # 'bagging_fraction': 0.8, 
        'bagging_freq': 0,  
        'verbose': -1 ,   
        'metric': 'rmse',     
        'num_leaves': 51,     
        'learning_rate': 0.001,
        'max_depth':2,
        #'lambda_l1':0.01,
        #'lambda_l2':0.5,
        'seed':42,
        #'n_estimators': 978,
        'num_iterations':5000}

# 訓練 LightGBM 模型
model = lgb.train(
    params,
    train_data,
    num_boost_round=500,            # 最大迭代次數
    valid_sets=[train_data, test_data],  # 驗證數據集
    valid_names=['train', 'test'],
    early_stopping_rounds=50        # 提前停止迭代的條件
)
# 預測測試集的離職機率

'''
# 將離職機率與員工對應起來，並輸出結果
employee_ids_test = X.loc[X_test.index, 'EMP_NO']  # 獲取測試集中的員工 ID
results = pd.X({
    'EMP_NO': employee_ids_test,
    'turnover_probability': y_prob
})

# 查看預測結果
print(results)

# 計算 AUC 作為模型評估
auc_score = roc_auc_score(y_test, y_prob)
print(f'AUC Score: {auc_score}')
'''


# In[87]:


y_prob = model.predict(X_test)  # 每個樣本的離職機率
y_prob


# In[88]:


real_pred_y = model.predict(predict_x)
#read_pred_y_prob = model.predict(predict_x)
print (len(real_pred_y))
real_pred_y
df_gbm_pred = pd.DataFrame(real_pred_y,columns=['lightgbm_prediction_prob'])
df_gbm_pred


# In[89]:


df_test_rest_index = df_test.reset_index()
df_to_boss = pd.concat([df_test_rest_index,df_gbm_pred],axis=1)
df_to_boss.to_excel('makeyourbosshappy.xlsx')


# In[90]:


print(y_train.value_counts())
print(y_test.value_counts())
print(X_train.describe())
print(X_train.isnull().sum())  # 檢查是否有 NaN 值
print((X_train == 0).sum())    # 檢查是否有全為 0 的特徵
y_test


# In[63]:


df_test = pd.DataFrame(df_test,columns=['EMP_NO',
 'EMP_NAME',
 'SEX_FLAG',
# 'ENTER_DATE',
# 'START_DATE',
 'CHANGE_TYPE',
 'EMP_TYPE',
 'EDUCATION',
 'DEPT_ID',
 'TITLE_ID',
 #'TITLE_DATE',
 'FUNC_ID', 'FUNC_DATE','JOBGRADE_ID', 'JOBLEVEL_ID', 'GRADE_DATE', 'CHANGE_NO',
'UPD_TIME', 'UNIT_TYPE', 'DEPT_LEVEL', 'EXIST_FLAG','IS_DC_CENTER', 'LEVEL2_IS_DC_CENTER', 'ACTUAL_PARENT_UNIT_ID',
'SLRY_UNIT_ID', 'age', 'interval', 'interval_year_x', 'UNIT_ID_A000','UNIT_ID_A001', 'UNIT_ID_A0B0', 'UNIT_ID_A0C0', 'UNIT_ID_A0M0',
'UNIT_ID_A0T0', 'UNIT_ID_AA30', 'UNIT_ID_AA31', 'UNIT_ID_AA32','UNIT_ID_B0P0', 'UNIT_ID_C000', 'UNIT_ID_C001', 'UNIT_ID_C002', 
'UNIT_ID_C003', 'UNIT_ID_C004', 'UNIT_ID_D000', 'UNIT_ID_D0D1','UNIT_ID_D0D2', 'UNIT_ID_D0G0', 'UNIT_ID_D0J0', 'UNIT_ID_DBP0', 
'UNIT_ID_DCD0', 'UNIT_ID_DCP0', 'UNIT_ID_DFD0', 'UNIT_ID_DFP0','UNIT_ID_DHD0', 'UNIT_ID_DHG0', 'UNIT_ID_DHP0', 'UNIT_ID_DKD0', 
'UNIT_ID_DKP0', 'UNIT_ID_DKP1', 'UNIT_ID_E000', 'UNIT_ID_E0G0','UNIT_ID_E0H0', 'UNIT_ID_E0I0', 'UNIT_ID_E0J0', 'UNIT_ID_E0P0', 
'UNIT_ID_E0Q0', 'UNIT_ID_E0R0', 'UNIT_ID_F000', 'UNIT_ID_F0A0','UNIT_ID_F0F0', 'UNIT_ID_F0T0', 'UNIT_ID_G000', 'UNIT_ID_G100', 
'UNIT_ID_G101', 'UNIT_ID_G102', 'UNIT_ID_G103', 'UNIT_ID_G104','UNIT_ID_G105', 'UNIT_ID_G106', 'UNIT_ID_G200', 'UNIT_ID_G201', 
'UNIT_ID_G202', 'UNIT_ID_G203', 'UNIT_ID_GA01', 'UNIT_ID_GA02','UNIT_ID_GA03', 'UNIT_ID_GB00', 'UNIT_ID_GB01', 'UNIT_ID_GC00', 
'UNIT_ID_GC01', 'UNIT_ID_GC02', 'UNIT_ID_GC03', 'UNIT_ID_GD00','UNIT_ID_GD01', 'UNIT_ID_GD02', 'UNIT_ID_GE01', 'UNIT_ID_GE02', 
'UNIT_ID_GE03', 'UNIT_ID_GF00', 'UNIT_ID_GF01', 'UNIT_ID_GF02','UNIT_ID_GG00', 'UNIT_ID_GG01', 'UNIT_ID_GH00', 'UNIT_ID_GH01', 
'UNIT_ID_GH02', 'UNIT_ID_GI00', 'UNIT_ID_GI01', 'UNIT_ID_GI02','UNIT_ID_GI03', 'UNIT_ID_GI04', 'UNIT_ID_H000', 'UNIT_ID_H0G0', 
'UNIT_ID_H0J0', 'UNIT_ID_HCD0', 'UNIT_ID_HCP0', 'UNIT_ID_I000','UNIT_ID_I0E0', 'UNIT_ID_I0P0', 'UNIT_ID_I0S0', 'UNIT_ID_I100', 
'UNIT_ID_I101', 'UNIT_ID_I102', 'UNIT_ID_I103', 'UNIT_ID_I104','UNIT_ID_I105', 'UNIT_ID_I106', 'UNIT_ID_I200', 'UNIT_ID_I201', 
'UNIT_ID_I202', 'UNIT_ID_I301', 'UNIT_ID_I302', 'UNIT_ID_J000','UNIT_ID_J0J0', 'UNIT_ID_J100', 'UNIT_ID_J101', 'UNIT_ID_J102', 
'UNIT_ID_J103', 'UNIT_ID_J104', 'UNIT_ID_K000', 'UNIT_ID_K0G0','UNIT_ID_K0J0', 'UNIT_ID_KCD1', 'UNIT_ID_KCD2', 'UNIT_ID_KCD3', 
'UNIT_ID_KCP1', 'UNIT_ID_KKD0', 'UNIT_ID_KKP0', 'UNIT_ID_L000','UNIT_ID_L0D1', 'UNIT_ID_L0D2', 'UNIT_ID_L0D3', 'UNIT_ID_L0G0', 
'UNIT_ID_L0J0', 'UNIT_ID_L0P0', 'UNIT_ID_L0P3', 'UNIT_ID_LCD0','UNIT_ID_LCP0', 'UNIT_ID_LFD0', 'UNIT_ID_LFP0', 'UNIT_ID_LKD0', 
'UNIT_ID_LKP0', 'UNIT_ID_LWD1', 'UNIT_ID_M000', 'UNIT_ID_M0A0','UNIT_ID_M0F0', 'UNIT_ID_M0H0', 'UNIT_ID_N000', 'UNIT_ID_O000', 
'UNIT_ID_O0F0', 'UNIT_ID_O0M0', 'UNIT_ID_P000', 'UNIT_ID_P0P0','UNIT_ID_P0T0', 'UNIT_ID_P101', 'UNIT_ID_P102', 'UNIT_ID_P200', 
'UNIT_ID_P201', 'UNIT_ID_P202', 'UNIT_ID_P203', 'UNIT_ID_Q000','UNIT_ID_QA00', 'UNIT_ID_QA01', 'UNIT_ID_QA02', 'UNIT_ID_QA03', 
'UNIT_ID_QB00', 'UNIT_ID_QB01', 'UNIT_ID_QB02', 'UNIT_ID_QC00','UNIT_ID_QC01', 'UNIT_ID_QC02', 'UNIT_ID_QC03', 'UNIT_ID_QD01', 
'UNIT_ID_QD02', 'UNIT_ID_QD03', 'UNIT_ID_QD04', 'UNIT_ID_QD05','UNIT_ID_QD06', 'UNIT_ID_QD07', 'UNIT_ID_QD08', 'UNIT_ID_QE00', 
'UNIT_ID_QE01', 'UNIT_ID_QE02', 'UNIT_ID_QE03', 'UNIT_ID_QE04','UNIT_ID_QE05', 'UNIT_ID_QE06', 'UNIT_ID_QE07', 'UNIT_ID_QE08', 
'UNIT_ID_QE09', 'UNIT_ID_QF00', 'UNIT_ID_QF01', 'UNIT_ID_QF02','UNIT_ID_QF03', 'UNIT_ID_QF04', 'UNIT_ID_QF06', 'UNIT_ID_QF07', 
'UNIT_ID_QK01', 'UNIT_ID_QK02', 'UNIT_ID_QK03', 'UNIT_ID_QK04','UNIT_ID_QK05', 'UNIT_ID_QK06', 'UNIT_ID_QK07', 'UNIT_ID_QL01', 
'UNIT_ID_QL02', 'UNIT_ID_QL04', 'UNIT_ID_QL05', 'UNIT_ID_QL06','UNIT_ID_QL07', 'UNIT_ID_QT01', 'UNIT_ID_QT02', 'UNIT_ID_QT03', 
'UNIT_ID_QT04', 'UNIT_ID_QU01', 'UNIT_ID_QU02', 'UNIT_ID_QU03','UNIT_ID_QU04', 'UNIT_ID_QU05', 'UNIT_ID_QU06', 'UNIT_ID_QU07', 
'UNIT_ID_QU08', 'UNIT_ID_QY01', 'UNIT_ID_QY02', 'UNIT_ID_QY03','UNIT_ID_QY04', 'UNIT_ID_R000', 'UNIT_ID_RF00', 'UNIT_ID_RF01', 
'UNIT_ID_S000', 'UNIT_ID_SA00', 'UNIT_ID_SA01', 'UNIT_ID_SB00','UNIT_ID_SB01', 'UNIT_ID_SC00', 'UNIT_ID_SC01', 'UNIT_ID_SC02', 
'UNIT_ID_T000', 'UNIT_ID_T0G0', 'UNIT_ID_T0J0', 'UNIT_ID_TCD1','UNIT_ID_TCD2', 'UNIT_ID_TCD3', 'UNIT_ID_TCP1', 'UNIT_ID_TKD0', 
'UNIT_ID_TKP0', 'UNIT_ID_U000', 'UNIT_ID_U0D0', 'UNIT_ID_U0G0','UNIT_ID_U0J0', 'UNIT_ID_UCD0', 'UNIT_ID_UCP0', 'UNIT_ID_UCP1', 
'UNIT_ID_UCP2', 'UNIT_ID_UCP3', 'UNIT_ID_UCP4', 'UNIT_ID_UCP5','UNIT_ID_UCP6', 'UNIT_ID_UCP7', 'UNIT_ID_UCP8', 'UNIT_ID_V000', 
'UNIT_ID_V100', 'UNIT_ID_V101', 'UNIT_ID_V102', 'UNIT_ID_V103','UNIT_ID_V104', 'UNIT_ID_V105', 'UNIT_ID_V106', 'UNIT_ID_V200', 
'UNIT_ID_V201', 'UNIT_ID_V300', 'UNIT_ID_V301', 'UNIT_ID_V401','UNIT_ID_V402', 'UNIT_ID_V403', 'UNIT_ID_V404', 'UNIT_ID_V500', 
'UNIT_ID_V501', 'UNIT_ID_V502', 'UNIT_ID_W000', 'UNIT_ID_W100','UNIT_ID_W101', 'UNIT_ID_W102', 'UNIT_ID_W200', 'UNIT_ID_W201', 
'UNIT_ID_W202', 'UNIT_ID_WA00', 'UNIT_ID_WA01', 'UNIT_ID_WA02','UNIT_ID_WA03', 'UNIT_ID_WA04', 'UNIT_ID_WB00', 'UNIT_ID_WB01', 
'UNIT_ID_WC00', 'UNIT_ID_WC01', 'UNIT_ID_WC02', 'UNIT_ID_WD00','UNIT_ID_WD01', 'UNIT_ID_WD02', 'UNIT_ID_WE00', 'UNIT_ID_WE01', 
'UNIT_ID_WF00', 'UNIT_ID_WF01', 'UNIT_ID_WF02', 'UNIT_ID_WF03','UNIT_ID_WF04', 'UNIT_ID_WG00', 'UNIT_ID_WG01', 'UNIT_ID_WG02', 
'UNIT_ID_WH00', 'UNIT_ID_WH01', 'UNIT_ID_WH02', 'UNIT_ID_WH03','UNIT_ID_X000', 'UNIT_ID_X001', 'UNIT_ID_X0F0', 'UNIT_ID_Y000', 
'UNIT_ID_Y0D0', 'UNIT_ID_Y0G0', 'UNIT_ID_Y0J0', 'UNIT_ID_YCD0','UNIT_ID_YCP0', 'UNIT_ID_YCP1', 'UNIT_ID_YKD0', 'UNIT_ID_YKP0', 
'UNIT_ID_Z000', 'UNIT_ID_ZA01', 'UNIT_ID_ZA02', 'UNIT_ID_ZA03','UNIT_ID_ZA04', 'UNIT_ID_ZD01', 'UNIT_ID_ZD02', 'UNIT_ID_ZE00', 
'UNIT_ID_ZE01', 'UNIT_ID_ZF00', 'UNIT_ID_ZF01', 'UNIT_ID_ZH01','UNIT_ID_ZH02', 'UNIT_ID_ZI01', 'UNIT_ID_ZI02', 'UNIT_ID_ZK00', 
'UNIT_ID_ZK01', 'UNIT_ID_ZK02', 'UNIT_ID_ZK03', 'UNIT_ID_ZK04','UNIT_ID_ZK05', 'UNIT_ID_ZL01', 'UNIT_ID_ZL02', 'UNIT_ID_ZL03', 
'UNIT_ID_ZL04', 'UNIT_ID_ZL05', 'UNIT_ID_ZL06', 'UNIT_ID_ZL07','UNIT_ID_ZL08', 'UNIT_ID_ZL09', 'UNIT_ID_ZL10', 'UNIT_ID_ZL11', 
'UNIT_ID_ZL12', 'UNIT_ID_ZL13', 'UNIT_ID_ZL14', 'UNIT_ID_ZL15','UNIT_ID_ZL16', 'UNIT_ID_ZL17', 'UNIT_ID_ZL18', 'UNIT_ID_ZL19', 
'UNIT_ID_ZL22', 'UNIT_ID_ZL23', 'UNIT_ID_ZL24', 'UNIT_ID_ZL25','UNIT_ID_ZL26', 'UNIT_ID_ZL28', 'UNIT_ID_ZMF0', 'UNIT_ID_ZN00', 
'UNIT_ID_ZN01', 'UNIT_ID_ZP00', 'UNIT_ID_ZP01', 'UNIT_ID_ZP02','UNIT_ID_ZP03', 'UNIT_ID_ZP05', 'UNIT_ID_ZQ00', 'UNIT_ID_ZQ01', 
'UNIT_ID_ZQ02', 'UNIT_ID_ZQ03', 'UNIT_ID_ZQ04', 'UNIT_ID_ZQ05','UNIT_ID_ZQ06', 'UNIT_ID_ZQ07', 'UNIT_ID_ZS00', 'UNIT_ID_ZS01', 
'UNIT_ID_ZS03', 'UNIT_ID_ZS04', 'UNIT_ID_ZT00', 'UNIT_ID_ZT01','UNIT_ID_ZT02', 'UNIT_ID_ZT03', 'UNIT_ID_ZT04', 'UNIT_ID_ZT05', 
'PARENT_UNIT_ID_A000', 'PARENT_UNIT_ID_AA30', 'PARENT_UNIT_ID_B000','PARENT_UNIT_ID_C000', 'PARENT_UNIT_ID_D000', 'PARENT_UNIT_ID_E000', 
'PARENT_UNIT_ID_F000', 'PARENT_UNIT_ID_G000', 'PARENT_UNIT_ID_G100','PARENT_UNIT_ID_G200', 'PARENT_UNIT_ID_GB00', 'PARENT_UNIT_ID_GC00', 
'PARENT_UNIT_ID_GD00', 'PARENT_UNIT_ID_GE00', 'PARENT_UNIT_ID_GF00','PARENT_UNIT_ID_GG00', 'PARENT_UNIT_ID_GH00', 'PARENT_UNIT_ID_GI00', 
'PARENT_UNIT_ID_H000', 'PARENT_UNIT_ID_I000', 'PARENT_UNIT_ID_I100','PARENT_UNIT_ID_I200', 'PARENT_UNIT_ID_I300', 'PARENT_UNIT_ID_J000', 
'PARENT_UNIT_ID_J100', 'PARENT_UNIT_ID_K000', 'PARENT_UNIT_ID_L000','PARENT_UNIT_ID_M000', 'PARENT_UNIT_ID_N000', 'PARENT_UNIT_ID_O000', 
'PARENT_UNIT_ID_P000', 'PARENT_UNIT_ID_P200', 'PARENT_UNIT_ID_Q000','PARENT_UNIT_ID_QA00', 'PARENT_UNIT_ID_QB00', 'PARENT_UNIT_ID_QC00', 
'PARENT_UNIT_ID_QE00', 'PARENT_UNIT_ID_QF00', 'PARENT_UNIT_ID_R000','PARENT_UNIT_ID_RF00', 'PARENT_UNIT_ID_S000', 'PARENT_UNIT_ID_SA00', 
'PARENT_UNIT_ID_SB00', 'PARENT_UNIT_ID_SC00', 'PARENT_UNIT_ID_T000','PARENT_UNIT_ID_U000', 'PARENT_UNIT_ID_V000', 'PARENT_UNIT_ID_V100', 
'PARENT_UNIT_ID_V200', 'PARENT_UNIT_ID_V300', 'PARENT_UNIT_ID_V400','PARENT_UNIT_ID_V500', 'PARENT_UNIT_ID_W000', 'PARENT_UNIT_ID_W100', 
'PARENT_UNIT_ID_W200', 'PARENT_UNIT_ID_WA00', 'PARENT_UNIT_ID_WB00','PARENT_UNIT_ID_WC00', 'PARENT_UNIT_ID_WD00', 'PARENT_UNIT_ID_WE00', 
'PARENT_UNIT_ID_WF00', 'PARENT_UNIT_ID_WG00', 'PARENT_UNIT_ID_WH00','PARENT_UNIT_ID_X000', 'PARENT_UNIT_ID_Y000', 'PARENT_UNIT_ID_Z000', 
'PARENT_UNIT_ID_ZA00', 'PARENT_UNIT_ID_ZE00', 'PARENT_UNIT_ID_ZK00','PARENT_UNIT_ID_ZN00', 'PARENT_UNIT_ID_ZP00', 'PARENT_UNIT_ID_ZQ00', 
'PARENT_UNIT_ID_ZS00', 'PARENT_UNIT_ID_ZT00', 'LEVEL3_UNIT_ID_A000','LEVEL3_UNIT_ID_A001', 'LEVEL3_UNIT_ID_A0B0', 'LEVEL3_UNIT_ID_A0C0',
'LEVEL3_UNIT_ID_A0M0', 'LEVEL3_UNIT_ID_A0T0', 'LEVEL3_UNIT_ID_AA30','LEVEL3_UNIT_ID_AA31', 'LEVEL3_UNIT_ID_AA32', 'LEVEL3_UNIT_ID_B0P0', 
'LEVEL3_UNIT_ID_C000', 'LEVEL3_UNIT_ID_C001', 'LEVEL3_UNIT_ID_C002','LEVEL3_UNIT_ID_C003', 'LEVEL3_UNIT_ID_C004', 'LEVEL3_UNIT_ID_D000', 
'LEVEL3_UNIT_ID_D0D1', 'LEVEL3_UNIT_ID_D0D2', 'LEVEL3_UNIT_ID_D0G0','LEVEL3_UNIT_ID_D0J0', 'LEVEL3_UNIT_ID_DBP0', 'LEVEL3_UNIT_ID_DCD0', 
'LEVEL3_UNIT_ID_DCP0', 'LEVEL3_UNIT_ID_DFD0', 'LEVEL3_UNIT_ID_DFP0','LEVEL3_UNIT_ID_DHD0', 'LEVEL3_UNIT_ID_DHG0', 'LEVEL3_UNIT_ID_DHP0', 
'LEVEL3_UNIT_ID_DKD0', 'LEVEL3_UNIT_ID_DKP0', 'LEVEL3_UNIT_ID_DKP1','LEVEL3_UNIT_ID_E000', 'LEVEL3_UNIT_ID_E0G0', 'LEVEL3_UNIT_ID_E0H0', 
'LEVEL3_UNIT_ID_E0I0', 'LEVEL3_UNIT_ID_E0J0', 'LEVEL3_UNIT_ID_E0P0','LEVEL3_UNIT_ID_E0Q0', 'LEVEL3_UNIT_ID_E0R0', 'LEVEL3_UNIT_ID_F000', 
'LEVEL3_UNIT_ID_F0A0', 'LEVEL3_UNIT_ID_F0F0', 'LEVEL3_UNIT_ID_F0T0','LEVEL3_UNIT_ID_G000', 'LEVEL3_UNIT_ID_G100', 'LEVEL3_UNIT_ID_G101', 
'LEVEL3_UNIT_ID_G102', 'LEVEL3_UNIT_ID_G103', 'LEVEL3_UNIT_ID_G104','LEVEL3_UNIT_ID_G105', 'LEVEL3_UNIT_ID_G106', 'LEVEL3_UNIT_ID_G200', 
'LEVEL3_UNIT_ID_G201', 'LEVEL3_UNIT_ID_G202', 'LEVEL3_UNIT_ID_G203','LEVEL3_UNIT_ID_GA01', 'LEVEL3_UNIT_ID_GA02', 'LEVEL3_UNIT_ID_GA03', 
'LEVEL3_UNIT_ID_GB00', 'LEVEL3_UNIT_ID_GB01', 'LEVEL3_UNIT_ID_GC00','LEVEL3_UNIT_ID_GC01', 'LEVEL3_UNIT_ID_GC02', 'LEVEL3_UNIT_ID_GC03', 
'LEVEL3_UNIT_ID_GD00', 'LEVEL3_UNIT_ID_GD01', 'LEVEL3_UNIT_ID_GD02', 'LEVEL3_UNIT_ID_GE01', 'LEVEL3_UNIT_ID_GE02', 'LEVEL3_UNIT_ID_GE03', 
'LEVEL3_UNIT_ID_GF00', 'LEVEL3_UNIT_ID_GF01', 'LEVEL3_UNIT_ID_GF02', 'LEVEL3_UNIT_ID_GG00', 'LEVEL3_UNIT_ID_GG01', 'LEVEL3_UNIT_ID_GH00', 
'LEVEL3_UNIT_ID_GH01', 'LEVEL3_UNIT_ID_GH02', 'LEVEL3_UNIT_ID_GI00', 'LEVEL3_UNIT_ID_GI01', 'LEVEL3_UNIT_ID_GI02', 'LEVEL3_UNIT_ID_GI03', 
'LEVEL3_UNIT_ID_GI04', 'LEVEL3_UNIT_ID_H000', 'LEVEL3_UNIT_ID_H0G0', 'LEVEL3_UNIT_ID_H0J0', 'LEVEL3_UNIT_ID_HCD0', 'LEVEL3_UNIT_ID_HCP0', 
'LEVEL3_UNIT_ID_I000', 'LEVEL3_UNIT_ID_I0E0', 'LEVEL3_UNIT_ID_I0P0', 'LEVEL3_UNIT_ID_I0S0', 'LEVEL3_UNIT_ID_I100', 'LEVEL3_UNIT_ID_I101', 
'LEVEL3_UNIT_ID_I102', 'LEVEL3_UNIT_ID_I103', 'LEVEL3_UNIT_ID_I104', 'LEVEL3_UNIT_ID_I105', 'LEVEL3_UNIT_ID_I106', 'LEVEL3_UNIT_ID_I200', 
'LEVEL3_UNIT_ID_I201', 'LEVEL3_UNIT_ID_I202', 'LEVEL3_UNIT_ID_I301', 'LEVEL3_UNIT_ID_I302', 'LEVEL3_UNIT_ID_J000', 'LEVEL3_UNIT_ID_J0J0', 
'LEVEL3_UNIT_ID_J100', 'LEVEL3_UNIT_ID_J101', 'LEVEL3_UNIT_ID_J102', 'LEVEL3_UNIT_ID_J103', 'LEVEL3_UNIT_ID_J104', 'LEVEL3_UNIT_ID_K000', 
'LEVEL3_UNIT_ID_K0G0', 'LEVEL3_UNIT_ID_K0J0', 'LEVEL3_UNIT_ID_KCD1', 'LEVEL3_UNIT_ID_KCD2', 'LEVEL3_UNIT_ID_KCD3', 'LEVEL3_UNIT_ID_KCP1', 
'LEVEL3_UNIT_ID_KKD0', 'LEVEL3_UNIT_ID_KKP0', 'LEVEL3_UNIT_ID_L000', 'LEVEL3_UNIT_ID_L0D1', 'LEVEL3_UNIT_ID_L0D2', 'LEVEL3_UNIT_ID_L0D3', 
'LEVEL3_UNIT_ID_L0G0', 'LEVEL3_UNIT_ID_L0J0', 'LEVEL3_UNIT_ID_L0P0', 'LEVEL3_UNIT_ID_L0P3', 'LEVEL3_UNIT_ID_LCD0', 'LEVEL3_UNIT_ID_LCP0', 
'LEVEL3_UNIT_ID_LFD0', 'LEVEL3_UNIT_ID_LFP0', 'LEVEL3_UNIT_ID_LKD0','LEVEL3_UNIT_ID_LKP0', 'LEVEL3_UNIT_ID_LWD1', 'LEVEL3_UNIT_ID_M000', 
'LEVEL3_UNIT_ID_M0A0', 'LEVEL3_UNIT_ID_M0F0', 'LEVEL3_UNIT_ID_M0H0','LEVEL3_UNIT_ID_N000', 'LEVEL3_UNIT_ID_O000', 'LEVEL3_UNIT_ID_O0F0', 
'LEVEL3_UNIT_ID_O0M0', 'LEVEL3_UNIT_ID_P000', 'LEVEL3_UNIT_ID_P0P0','LEVEL3_UNIT_ID_P0T0', 'LEVEL3_UNIT_ID_P101', 'LEVEL3_UNIT_ID_P102', 
'LEVEL3_UNIT_ID_P200', 'LEVEL3_UNIT_ID_P201', 'LEVEL3_UNIT_ID_P202','LEVEL3_UNIT_ID_P203', 'LEVEL3_UNIT_ID_Q000', 'LEVEL3_UNIT_ID_QA00', 
'LEVEL3_UNIT_ID_QA01', 'LEVEL3_UNIT_ID_QA02', 'LEVEL3_UNIT_ID_QA03','LEVEL3_UNIT_ID_QB00', 'LEVEL3_UNIT_ID_QB01', 'LEVEL3_UNIT_ID_QB02', 
'LEVEL3_UNIT_ID_QC00', 'LEVEL3_UNIT_ID_QC01', 'LEVEL3_UNIT_ID_QC02','LEVEL3_UNIT_ID_QC03', 'LEVEL3_UNIT_ID_QD01', 'LEVEL3_UNIT_ID_QD02', 
'LEVEL3_UNIT_ID_QD03', 'LEVEL3_UNIT_ID_QD04', 'LEVEL3_UNIT_ID_QD05','LEVEL3_UNIT_ID_QD06', 'LEVEL3_UNIT_ID_QD07', 'LEVEL3_UNIT_ID_QD08', 
'LEVEL3_UNIT_ID_QE00', 'LEVEL3_UNIT_ID_QE01', 'LEVEL3_UNIT_ID_QE02','LEVEL3_UNIT_ID_QE03', 'LEVEL3_UNIT_ID_QE04', 'LEVEL3_UNIT_ID_QE05', 
'LEVEL3_UNIT_ID_QE06', 'LEVEL3_UNIT_ID_QE07', 'LEVEL3_UNIT_ID_QE08','LEVEL3_UNIT_ID_QE09', 'LEVEL3_UNIT_ID_QF00', 'LEVEL3_UNIT_ID_QF01', 
'LEVEL3_UNIT_ID_QF02', 'LEVEL3_UNIT_ID_QF03', 'LEVEL3_UNIT_ID_QF04','LEVEL3_UNIT_ID_QF06', 'LEVEL3_UNIT_ID_QF07', 'LEVEL3_UNIT_ID_QK01', 
'LEVEL3_UNIT_ID_QK02', 'LEVEL3_UNIT_ID_QK03', 'LEVEL3_UNIT_ID_QK04','LEVEL3_UNIT_ID_QK05', 'LEVEL3_UNIT_ID_QK06', 'LEVEL3_UNIT_ID_QK07', 
'LEVEL3_UNIT_ID_QL01', 'LEVEL3_UNIT_ID_QL02', 'LEVEL3_UNIT_ID_QL04','LEVEL3_UNIT_ID_QL05', 'LEVEL3_UNIT_ID_QL06', 'LEVEL3_UNIT_ID_QL07', 
'LEVEL3_UNIT_ID_QT01', 'LEVEL3_UNIT_ID_QT02', 'LEVEL3_UNIT_ID_QT03','LEVEL3_UNIT_ID_QT04', 'LEVEL3_UNIT_ID_QU01', 'LEVEL3_UNIT_ID_QU02', 
'LEVEL3_UNIT_ID_QU03', 'LEVEL3_UNIT_ID_QU04', 'LEVEL3_UNIT_ID_QU05','LEVEL3_UNIT_ID_QU06', 'LEVEL3_UNIT_ID_QU07', 'LEVEL3_UNIT_ID_QU08', 
'LEVEL3_UNIT_ID_QY01', 'LEVEL3_UNIT_ID_QY02', 'LEVEL3_UNIT_ID_QY03','LEVEL3_UNIT_ID_QY04', 'LEVEL3_UNIT_ID_R000', 'LEVEL3_UNIT_ID_RF00', 
'LEVEL3_UNIT_ID_RF01', 'LEVEL3_UNIT_ID_S000', 'LEVEL3_UNIT_ID_SA00','LEVEL3_UNIT_ID_SA01', 'LEVEL3_UNIT_ID_SB00', 'LEVEL3_UNIT_ID_SB01', 
'LEVEL3_UNIT_ID_SC00', 'LEVEL3_UNIT_ID_SC01', 'LEVEL3_UNIT_ID_SC02','LEVEL3_UNIT_ID_T000', 'LEVEL3_UNIT_ID_T0G0', 'LEVEL3_UNIT_ID_T0J0', 
'LEVEL3_UNIT_ID_TCD1', 'LEVEL3_UNIT_ID_TCD2', 'LEVEL3_UNIT_ID_TCD3','LEVEL3_UNIT_ID_TCP1', 'LEVEL3_UNIT_ID_TKD0', 'LEVEL3_UNIT_ID_TKP0', 
'LEVEL3_UNIT_ID_U000', 'LEVEL3_UNIT_ID_U0D0', 'LEVEL3_UNIT_ID_U0G0','LEVEL3_UNIT_ID_U0J0', 'LEVEL3_UNIT_ID_UCD0', 'LEVEL3_UNIT_ID_UCP0', 
'LEVEL3_UNIT_ID_UCP1', 'LEVEL3_UNIT_ID_UCP2', 'LEVEL3_UNIT_ID_UCP3','LEVEL3_UNIT_ID_UCP4', 'LEVEL3_UNIT_ID_UCP5', 'LEVEL3_UNIT_ID_UCP6', 
'LEVEL3_UNIT_ID_UCP7', 'LEVEL3_UNIT_ID_UCP8', 'LEVEL3_UNIT_ID_V000', 'LEVEL3_UNIT_ID_V100', 'LEVEL3_UNIT_ID_V101', 'LEVEL3_UNIT_ID_V102', 
'LEVEL3_UNIT_ID_V103', 'LEVEL3_UNIT_ID_V104', 'LEVEL3_UNIT_ID_V105', 'LEVEL3_UNIT_ID_V106', 'LEVEL3_UNIT_ID_V200', 'LEVEL3_UNIT_ID_V201', 
'LEVEL3_UNIT_ID_V300', 'LEVEL3_UNIT_ID_V301', 'LEVEL3_UNIT_ID_V401', 'LEVEL3_UNIT_ID_V402', 'LEVEL3_UNIT_ID_V403', 'LEVEL3_UNIT_ID_V404', 
'LEVEL3_UNIT_ID_V500', 'LEVEL3_UNIT_ID_V501', 'LEVEL3_UNIT_ID_V502', 'LEVEL3_UNIT_ID_W000', 'LEVEL3_UNIT_ID_W100', 'LEVEL3_UNIT_ID_W101', 
'LEVEL3_UNIT_ID_W102', 'LEVEL3_UNIT_ID_W200', 'LEVEL3_UNIT_ID_W201','LEVEL3_UNIT_ID_W202', 'LEVEL3_UNIT_ID_WA00', 'LEVEL3_UNIT_ID_WA01', 
'LEVEL3_UNIT_ID_WA02', 'LEVEL3_UNIT_ID_WA03', 'LEVEL3_UNIT_ID_WA04', 'LEVEL3_UNIT_ID_WB00', 'LEVEL3_UNIT_ID_WB01', 'LEVEL3_UNIT_ID_WC00',
'LEVEL3_UNIT_ID_WC01', 'LEVEL3_UNIT_ID_WC02', 'LEVEL3_UNIT_ID_WD00','LEVEL3_UNIT_ID_WD01', 'LEVEL3_UNIT_ID_WD02', 'LEVEL3_UNIT_ID_WE00', 
'LEVEL3_UNIT_ID_WE01', 'LEVEL3_UNIT_ID_WF00', 'LEVEL3_UNIT_ID_WF01','LEVEL3_UNIT_ID_WF02', 'LEVEL3_UNIT_ID_WF03', 'LEVEL3_UNIT_ID_WF04', 
'LEVEL3_UNIT_ID_WG00', 'LEVEL3_UNIT_ID_WG01', 'LEVEL3_UNIT_ID_WG02','LEVEL3_UNIT_ID_WH00', 'LEVEL3_UNIT_ID_WH01', 'LEVEL3_UNIT_ID_WH02',
'LEVEL3_UNIT_ID_WH03', 'LEVEL3_UNIT_ID_X000', 'LEVEL3_UNIT_ID_X001','LEVEL3_UNIT_ID_X0F0', 'LEVEL3_UNIT_ID_Y000', 'LEVEL3_UNIT_ID_Y0D0', 
'LEVEL3_UNIT_ID_Y0G0', 'LEVEL3_UNIT_ID_Y0J0', 'LEVEL3_UNIT_ID_YCD0','LEVEL3_UNIT_ID_YCP0', 'LEVEL3_UNIT_ID_YCP1', 'LEVEL3_UNIT_ID_YKD0', 
'LEVEL3_UNIT_ID_YKP0', 'LEVEL3_UNIT_ID_Z000', 'LEVEL3_UNIT_ID_ZA01', 'LEVEL3_UNIT_ID_ZA02', 'LEVEL3_UNIT_ID_ZA03', 'LEVEL3_UNIT_ID_ZA04', 
'LEVEL3_UNIT_ID_ZD01', 'LEVEL3_UNIT_ID_ZD02', 'LEVEL3_UNIT_ID_ZE00','LEVEL3_UNIT_ID_ZE01', 'LEVEL3_UNIT_ID_ZF00', 'LEVEL3_UNIT_ID_ZF01', 
                                                              'LEVEL3_UNIT_ID_ZH01', 'LEVEL3_UNIT_ID_ZH02', 'LEVEL3_UNIT_ID_ZI01', 'LEVEL3_UNIT_ID_ZI02', 
                                                              'LEVEL3_UNIT_ID_ZK00', 'LEVEL3_UNIT_ID_ZK01', 'LEVEL3_UNIT_ID_ZK02', 'LEVEL3_UNIT_ID_ZK03', 
                                                              'LEVEL3_UNIT_ID_ZK04', 'LEVEL3_UNIT_ID_ZK05', 'LEVEL3_UNIT_ID_ZL01', 'LEVEL3_UNIT_ID_ZL02', 
                                                              'LEVEL3_UNIT_ID_ZL03', 'LEVEL3_UNIT_ID_ZL04', 'LEVEL3_UNIT_ID_ZL05', 'LEVEL3_UNIT_ID_ZL06', 
                                                              'LEVEL3_UNIT_ID_ZL07', 'LEVEL3_UNIT_ID_ZL08', 'LEVEL3_UNIT_ID_ZL09', 'LEVEL3_UNIT_ID_ZL10', 
                                                              'LEVEL3_UNIT_ID_ZL11', 'LEVEL3_UNIT_ID_ZL12', 'LEVEL3_UNIT_ID_ZL13', 'LEVEL3_UNIT_ID_ZL14', 
                                                              'LEVEL3_UNIT_ID_ZL15', 'LEVEL3_UNIT_ID_ZL16', 'LEVEL3_UNIT_ID_ZL17', 'LEVEL3_UNIT_ID_ZL18', 
                                                              'LEVEL3_UNIT_ID_ZL19', 'LEVEL3_UNIT_ID_ZL22', 'LEVEL3_UNIT_ID_ZL23', 'LEVEL3_UNIT_ID_ZL24', 
                                                              'LEVEL3_UNIT_ID_ZL25', 'LEVEL3_UNIT_ID_ZL26', 'LEVEL3_UNIT_ID_ZL28', 'LEVEL3_UNIT_ID_ZMF0', 
                                                              'LEVEL3_UNIT_ID_ZN00', 'LEVEL3_UNIT_ID_ZN01', 'LEVEL3_UNIT_ID_ZP00', 'LEVEL3_UNIT_ID_ZP01', 
                                                              'LEVEL3_UNIT_ID_ZP02', 'LEVEL3_UNIT_ID_ZP03', 'LEVEL3_UNIT_ID_ZP05', 'LEVEL3_UNIT_ID_ZQ00', 
                                                              'LEVEL3_UNIT_ID_ZQ01', 'LEVEL3_UNIT_ID_ZQ02', 'LEVEL3_UNIT_ID_ZQ03', 'LEVEL3_UNIT_ID_ZQ04',
                                                              'LEVEL3_UNIT_ID_ZQ05', 'LEVEL3_UNIT_ID_ZQ06', 'LEVEL3_UNIT_ID_ZQ07', 'LEVEL3_UNIT_ID_ZS00',
                                                              'LEVEL3_UNIT_ID_ZS01', 'LEVEL3_UNIT_ID_ZS03', 'LEVEL3_UNIT_ID_ZS04', 'LEVEL3_UNIT_ID_ZT00', 
                                                              'LEVEL3_UNIT_ID_ZT01', 'LEVEL3_UNIT_ID_ZT02', 'LEVEL3_UNIT_ID_ZT03', 'LEVEL3_UNIT_ID_ZT04', 
                                                              'LEVEL3_UNIT_ID_ZT05', 'LEVEL2_UNIT_ID_A000', 'LEVEL2_UNIT_ID_AA30', 'LEVEL2_UNIT_ID_B000', 
                                                              'LEVEL2_UNIT_ID_C000', 'LEVEL2_UNIT_ID_D000', 'LEVEL2_UNIT_ID_E000', 'LEVEL2_UNIT_ID_F000', 
                                                              'LEVEL2_UNIT_ID_G000', 'LEVEL2_UNIT_ID_G100', 'LEVEL2_UNIT_ID_G200', 'LEVEL2_UNIT_ID_GB00', 
                                                              'LEVEL2_UNIT_ID_GC00', 'LEVEL2_UNIT_ID_GD00', 'LEVEL2_UNIT_ID_GE00', 'LEVEL2_UNIT_ID_GF00', 
                                                              'LEVEL2_UNIT_ID_GG00', 'LEVEL2_UNIT_ID_GH00', 'LEVEL2_UNIT_ID_GI00', 'LEVEL2_UNIT_ID_H000', 
                                                              'LEVEL2_UNIT_ID_I000', 'LEVEL2_UNIT_ID_I100', 'LEVEL2_UNIT_ID_I200', 'LEVEL2_UNIT_ID_I300', 
                                                              'LEVEL2_UNIT_ID_J000', 'LEVEL2_UNIT_ID_J100', 'LEVEL2_UNIT_ID_K000', 'LEVEL2_UNIT_ID_L000', 
                                                              'LEVEL2_UNIT_ID_M000', 'LEVEL2_UNIT_ID_N000', 'LEVEL2_UNIT_ID_O000', 'LEVEL2_UNIT_ID_P000', 
                                                              'LEVEL2_UNIT_ID_P200', 'LEVEL2_UNIT_ID_Q000', 'LEVEL2_UNIT_ID_QA00', 'LEVEL2_UNIT_ID_QB00', 
                                                              'LEVEL2_UNIT_ID_QC00', 'LEVEL2_UNIT_ID_QE00', 'LEVEL2_UNIT_ID_QF00', 'LEVEL2_UNIT_ID_R000', 
                                                              'LEVEL2_UNIT_ID_RF00', 'LEVEL2_UNIT_ID_S000', 'LEVEL2_UNIT_ID_SA00', 'LEVEL2_UNIT_ID_SB00',
                                                              'LEVEL2_UNIT_ID_SC00', 'LEVEL2_UNIT_ID_T000', 'LEVEL2_UNIT_ID_U000', 'LEVEL2_UNIT_ID_V000', 
                                                              'LEVEL2_UNIT_ID_V100', 'LEVEL2_UNIT_ID_V200', 'LEVEL2_UNIT_ID_V300', 'LEVEL2_UNIT_ID_V400',
                                                              'LEVEL2_UNIT_ID_V500', 'LEVEL2_UNIT_ID_W000', 'LEVEL2_UNIT_ID_W100', 'LEVEL2_UNIT_ID_W200', 
                                                              'LEVEL2_UNIT_ID_WA00', 'LEVEL2_UNIT_ID_WB00', 'LEVEL2_UNIT_ID_WC00', 'LEVEL2_UNIT_ID_WD00', 
                                                              'LEVEL2_UNIT_ID_WE00', 'LEVEL2_UNIT_ID_WF00', 'LEVEL2_UNIT_ID_WG00', 'LEVEL2_UNIT_ID_WH00', 
                                                              'LEVEL2_UNIT_ID_X000', 'LEVEL2_UNIT_ID_Y000', 'LEVEL2_UNIT_ID_Z000', 'LEVEL2_UNIT_ID_ZA00', 
                                                              'LEVEL2_UNIT_ID_ZE00', 'LEVEL2_UNIT_ID_ZK00', 'LEVEL2_UNIT_ID_ZN00', 'LEVEL2_UNIT_ID_ZP00', 
                                                              'LEVEL2_UNIT_ID_ZQ00', 'LEVEL2_UNIT_ID_ZS00', 'LEVEL2_UNIT_ID_ZT00', 'LEVEL1_UNIT_ID_AA00',
                                                              'LEVEL1_UNIT_ID_G000', 'LEVEL1_UNIT_ID_N000', 'LEVEL1_UNIT_ID_Q000', 'LEVEL1_UNIT_ID_R000',
                                                              'LEVEL1_UNIT_ID_S000', 'LEVEL1_UNIT_ID_V000', 'LEVEL1_UNIT_ID_W000', 'LEVEL1_UNIT_ID_Z000', 
                                                              'interval_year_y', 'promotion_x', 'promotion_y', 'promotion_total', '3year_promotion', '3_5year_promotion',
                                                              '5up_year_promotion', '3year_promotion_new', '3_5year_promotion_new', '5up_year_promotion_new', 'ENTER_DATE_year',
                                                              'ENTER_DATE_month', 'ENTER_DATE_day', 'START_DATE_year', 'START_DATE_month', 'START_DATE_day', 'END_DATE_YEAR', 
                                                              'END_DATE_MONTH', 'END_DATE_DATE', 'TITLE_DATE_year', 'TITLE_DATE_month', 'TITLE_DATE_day',  
                                                              '2008/12', '2009/01', '2009/02', '2009/03', '2009/04', '2009/05', '2009/06', '2009/07', '2009/08', '2009/09',
                                                              '2009/10', '2009/11', '2009/12', '2010/01', '2010/02', '2010/03', '2010/04', '2010/05', '2010/06', '2010/07',
                                                              '2010/08', '2010/09', '2010/10', '2010/11', '2010/12', '2011/01', '2011/02', '2011/03', '2011/04', '2011/05', 
                                                              '2011/06', '2011/07', '2011/08', '2011/09', '2011/10', '2011/11', '2011/12', '2012/01', '2012/02', '2012/03', 
                                                              '2012/04', '2012/05', '2012/06', '2012/07', '2012/08', '2012/09', '2012/10', '2012/11', '2012/12', '2013/01',
                                                              '2013/02', '2013/03', '2013/04', '2013/05', '2013/06', '2013/07', '2013/08', '2013/09', '2013/10', '2013/11', 
                                                              '2013/12', '2014/01', '2014/02', '2014/03', '2014/04', '2014/05', '2014/06', '2014/07', '2014/08', '2014/09', 
                                                              '2014/10', '2014/11', '2014/12', '2015/01', '2015/02', '2015/03', '2015/04', '2015/05', '2015/06', '2015/07', 
                                                              '2015/08', '2015/09', '2015/10', '2015/11', '2015/12', '2016/01', '2016/02', '2016/03', '2016/04', '2016/05', 
                                                              '2016/06', '2016/07', '2016/08', '2016/09', '2016/10', '2016/11', '2016/12', '2017/01', '2017/02', '2017/03',
                                                              '2017/04', '2017/05', '2017/06', '2017/07', '2017/08', '2017/09', '2017/10', '2017/11', '2017/12', '2018/01', 
                                                              '2018/02', '2018/03', '2018/04', '2018/05', '2018/06', '2018/07', '2018/08', '2018/09', '2018/10', '2018/11', 
                                                              '2018/12', '2019/01', '2019/02', '2019/03', '2019/04', '2019/05', '2019/06', '2019/07', '2019/08', '2019/09', 
                                                              '2019/10', '2019/11', '2019/12', '2020/01', '2020/02', '2020/03', '2020/04', '2020/05', '2020/06', '2020/07', 
                                                              '2020/08', '2020/09', '2020/10', '2020/11', '2020/12', '2021/01', '2021/02', '2021/03', '2021/04', '2021/05', 
                                                              '2021/06', '2021/07', '2021/08', '2021/09', '2021/10', '2021/11', '2021/12', '2022/01', '2022/02', '2022/03',
                                                              '2022/04', '2022/05', '2022/06', '2022/07', '2022/08', '2022/09', '2022/10', '2022/11', '2022/12', '2023/01', 
                                                              '2023/02', '2023/03', '2023/04', '2023/05', '2023/06', '2023/07', '2023/08', '2023/09', '2023/10', '2023/11', 
                                                              '2023/12', '2024/01', '2024/02', '2024/03', '2024/04', '2024/05', '2024/06', '2024/07', '2024/08', '2024/09', '2024/10', '2024/11', 'YYYY-NO', 'ABSN_DAY'])

#df_test.to_excel('df_test_202409.xlsx')


# In[ ]:





# In[64]:


list(df_test.columns)


# In[65]:


'''
# 轉換 EMP_STATUS 為數字類型，並處理轉換錯誤
#df_test['EMP_STATUS'] = pd.to_numeric(df_test['EMP_STATUS'], errors='coerce')

# 找到 EMP_STATUS 等於 4 的 EMP_NO 唯一值
emp_no_with_status_4 = df_test[df_test['EMP_STATUS'] == 4]['EMP_NO'].unique()

# 找到在 emp_no_with_status_4 中但不在 emp_no_with_other_status 中的 EMP_NO
filtered_emp_no = [emp_no for emp_no in emp_no_with_status_4 if emp_no not in df_train]

# 根據過濾後的 EMP_NO 篩選原始資料
df_cleaned = df_test[df_test['EMP_NO'].isin(filtered_emp_no)]

# 取出過濾後的 EMP_NO 唯一值
unique_emp_no_cleaned = df_cleaned['EMP_NO'].unique()

unique_emp_no_cleaned
'''


# In[74]:


##導入X_TEST

#print(df_test.dtypes)
# 特徵矩陣
X_new_employee = df_test[['EMP_NO',
 'EMP_NAME',
 'SEX_FLAG',
# 'ENTER_DATE',
# 'START_DATE',
 'CHANGE_TYPE',
 'EMP_TYPE',
 'EDUCATION',
 'DEPT_ID',
 'TITLE_ID',
 #'TITLE_DATE',
 'FUNC_ID', 'FUNC_DATE','JOBGRADE_ID', 'JOBLEVEL_ID', 'GRADE_DATE', 'CHANGE_NO',
'UPD_TIME', 'UNIT_TYPE', 'DEPT_LEVEL', 'EXIST_FLAG','IS_DC_CENTER', 'LEVEL2_IS_DC_CENTER', 'ACTUAL_PARENT_UNIT_ID',
'SLRY_UNIT_ID', 'age', 'interval', 'interval_year_x', 'UNIT_ID_A000','UNIT_ID_A001', 'UNIT_ID_A0B0', 'UNIT_ID_A0C0', 'UNIT_ID_A0M0',
'UNIT_ID_A0T0', 'UNIT_ID_AA30', 'UNIT_ID_AA31', 'UNIT_ID_AA32','UNIT_ID_B0P0', 'UNIT_ID_C000', 'UNIT_ID_C001', 'UNIT_ID_C002', 
'UNIT_ID_C003', 'UNIT_ID_C004', 'UNIT_ID_D000', 'UNIT_ID_D0D1','UNIT_ID_D0D2', 'UNIT_ID_D0G0', 'UNIT_ID_D0J0', 'UNIT_ID_DBP0', 
'UNIT_ID_DCD0', 'UNIT_ID_DCP0', 'UNIT_ID_DFD0', 'UNIT_ID_DFP0','UNIT_ID_DHD0', 'UNIT_ID_DHG0', 'UNIT_ID_DHP0', 'UNIT_ID_DKD0', 
'UNIT_ID_DKP0', 'UNIT_ID_DKP1', 'UNIT_ID_E000', 'UNIT_ID_E0G0','UNIT_ID_E0H0', 'UNIT_ID_E0I0', 'UNIT_ID_E0J0', 'UNIT_ID_E0P0', 
'UNIT_ID_E0Q0', 'UNIT_ID_E0R0', 'UNIT_ID_F000', 'UNIT_ID_F0A0','UNIT_ID_F0F0', 'UNIT_ID_F0T0', 'UNIT_ID_G000', 'UNIT_ID_G100', 
'UNIT_ID_G101', 'UNIT_ID_G102', 'UNIT_ID_G103', 'UNIT_ID_G104','UNIT_ID_G105', 'UNIT_ID_G106', 'UNIT_ID_G200', 'UNIT_ID_G201', 
'UNIT_ID_G202', 'UNIT_ID_G203', 'UNIT_ID_GA01', 'UNIT_ID_GA02','UNIT_ID_GA03', 'UNIT_ID_GB00', 'UNIT_ID_GB01', 'UNIT_ID_GC00', 
'UNIT_ID_GC01', 'UNIT_ID_GC02', 'UNIT_ID_GC03', 'UNIT_ID_GD00','UNIT_ID_GD01', 'UNIT_ID_GD02', 'UNIT_ID_GE01', 'UNIT_ID_GE02', 
'UNIT_ID_GE03', 'UNIT_ID_GF00', 'UNIT_ID_GF01', 'UNIT_ID_GF02','UNIT_ID_GG00', 'UNIT_ID_GG01', 'UNIT_ID_GH00', 'UNIT_ID_GH01', 
'UNIT_ID_GH02', 'UNIT_ID_GI00', 'UNIT_ID_GI01', 'UNIT_ID_GI02','UNIT_ID_GI03', 'UNIT_ID_GI04', 'UNIT_ID_H000', 'UNIT_ID_H0G0', 
'UNIT_ID_H0J0', 'UNIT_ID_HCD0', 'UNIT_ID_HCP0', 'UNIT_ID_I000','UNIT_ID_I0E0', 'UNIT_ID_I0P0', 'UNIT_ID_I0S0', 'UNIT_ID_I100', 
'UNIT_ID_I101', 'UNIT_ID_I102', 'UNIT_ID_I103', 'UNIT_ID_I104','UNIT_ID_I105', 'UNIT_ID_I106', 'UNIT_ID_I200', 'UNIT_ID_I201', 
'UNIT_ID_I202', 'UNIT_ID_I301', 'UNIT_ID_I302', 'UNIT_ID_J000','UNIT_ID_J0J0', 'UNIT_ID_J100', 'UNIT_ID_J101', 'UNIT_ID_J102', 
'UNIT_ID_J103', 'UNIT_ID_J104', 'UNIT_ID_K000', 'UNIT_ID_K0G0','UNIT_ID_K0J0', 'UNIT_ID_KCD1', 'UNIT_ID_KCD2', 'UNIT_ID_KCD3', 
'UNIT_ID_KCP1', 'UNIT_ID_KKD0', 'UNIT_ID_KKP0', 'UNIT_ID_L000','UNIT_ID_L0D1', 'UNIT_ID_L0D2', 'UNIT_ID_L0D3', 'UNIT_ID_L0G0', 
'UNIT_ID_L0J0', 'UNIT_ID_L0P0', 'UNIT_ID_L0P3', 'UNIT_ID_LCD0','UNIT_ID_LCP0', 'UNIT_ID_LFD0', 'UNIT_ID_LFP0', 'UNIT_ID_LKD0', 
'UNIT_ID_LKP0', 'UNIT_ID_LWD1', 'UNIT_ID_M000', 'UNIT_ID_M0A0','UNIT_ID_M0F0', 'UNIT_ID_M0H0', 'UNIT_ID_N000', 'UNIT_ID_O000', 
'UNIT_ID_O0F0', 'UNIT_ID_O0M0', 'UNIT_ID_P000', 'UNIT_ID_P0P0','UNIT_ID_P0T0', 'UNIT_ID_P101', 'UNIT_ID_P102', 'UNIT_ID_P200', 
'UNIT_ID_P201', 'UNIT_ID_P202', 'UNIT_ID_P203', 'UNIT_ID_Q000','UNIT_ID_QA00', 'UNIT_ID_QA01', 'UNIT_ID_QA02', 'UNIT_ID_QA03', 
'UNIT_ID_QB00', 'UNIT_ID_QB01', 'UNIT_ID_QB02', 'UNIT_ID_QC00','UNIT_ID_QC01', 'UNIT_ID_QC02', 'UNIT_ID_QC03', 'UNIT_ID_QD01', 
'UNIT_ID_QD02', 'UNIT_ID_QD03', 'UNIT_ID_QD04', 'UNIT_ID_QD05','UNIT_ID_QD06', 'UNIT_ID_QD07', 'UNIT_ID_QD08', 'UNIT_ID_QE00', 
'UNIT_ID_QE01', 'UNIT_ID_QE02', 'UNIT_ID_QE03', 'UNIT_ID_QE04','UNIT_ID_QE05', 'UNIT_ID_QE06', 'UNIT_ID_QE07', 'UNIT_ID_QE08', 
'UNIT_ID_QE09', 'UNIT_ID_QF00', 'UNIT_ID_QF01', 'UNIT_ID_QF02','UNIT_ID_QF03', 'UNIT_ID_QF04', 'UNIT_ID_QF06', 'UNIT_ID_QF07', 
'UNIT_ID_QK01', 'UNIT_ID_QK02', 'UNIT_ID_QK03', 'UNIT_ID_QK04','UNIT_ID_QK05', 'UNIT_ID_QK06', 'UNIT_ID_QK07', 'UNIT_ID_QL01', 
'UNIT_ID_QL02', 'UNIT_ID_QL04', 'UNIT_ID_QL05', 'UNIT_ID_QL06','UNIT_ID_QL07', 'UNIT_ID_QT01', 'UNIT_ID_QT02', 'UNIT_ID_QT03', 
'UNIT_ID_QT04', 'UNIT_ID_QU01', 'UNIT_ID_QU02', 'UNIT_ID_QU03','UNIT_ID_QU04', 'UNIT_ID_QU05', 'UNIT_ID_QU06', 'UNIT_ID_QU07', 
'UNIT_ID_QU08', 'UNIT_ID_QY01', 'UNIT_ID_QY02', 'UNIT_ID_QY03','UNIT_ID_QY04', 'UNIT_ID_R000', 'UNIT_ID_RF00', 'UNIT_ID_RF01', 
'UNIT_ID_S000', 'UNIT_ID_SA00', 'UNIT_ID_SA01', 'UNIT_ID_SB00','UNIT_ID_SB01', 'UNIT_ID_SC00', 'UNIT_ID_SC01', 'UNIT_ID_SC02', 
'UNIT_ID_T000', 'UNIT_ID_T0G0', 'UNIT_ID_T0J0', 'UNIT_ID_TCD1','UNIT_ID_TCD2', 'UNIT_ID_TCD3', 'UNIT_ID_TCP1', 'UNIT_ID_TKD0', 
'UNIT_ID_TKP0', 'UNIT_ID_U000', 'UNIT_ID_U0D0', 'UNIT_ID_U0G0','UNIT_ID_U0J0', 'UNIT_ID_UCD0', 'UNIT_ID_UCP0', 'UNIT_ID_UCP1', 
'UNIT_ID_UCP2', 'UNIT_ID_UCP3', 'UNIT_ID_UCP4', 'UNIT_ID_UCP5','UNIT_ID_UCP6', 'UNIT_ID_UCP7', 'UNIT_ID_UCP8', 'UNIT_ID_V000', 
'UNIT_ID_V100', 'UNIT_ID_V101', 'UNIT_ID_V102', 'UNIT_ID_V103','UNIT_ID_V104', 'UNIT_ID_V105', 'UNIT_ID_V106', 'UNIT_ID_V200', 
'UNIT_ID_V201', 'UNIT_ID_V300', 'UNIT_ID_V301', 'UNIT_ID_V401','UNIT_ID_V402', 'UNIT_ID_V403', 'UNIT_ID_V404', 'UNIT_ID_V500', 
'UNIT_ID_V501', 'UNIT_ID_V502', 'UNIT_ID_W000', 'UNIT_ID_W100','UNIT_ID_W101', 'UNIT_ID_W102', 'UNIT_ID_W200', 'UNIT_ID_W201', 
'UNIT_ID_W202', 'UNIT_ID_WA00', 'UNIT_ID_WA01', 'UNIT_ID_WA02','UNIT_ID_WA03', 'UNIT_ID_WA04', 'UNIT_ID_WB00', 'UNIT_ID_WB01', 
'UNIT_ID_WC00', 'UNIT_ID_WC01', 'UNIT_ID_WC02', 'UNIT_ID_WD00','UNIT_ID_WD01', 'UNIT_ID_WD02', 'UNIT_ID_WE00', 'UNIT_ID_WE01', 
'UNIT_ID_WF00', 'UNIT_ID_WF01', 'UNIT_ID_WF02', 'UNIT_ID_WF03','UNIT_ID_WF04', 'UNIT_ID_WG00', 'UNIT_ID_WG01', 'UNIT_ID_WG02', 
'UNIT_ID_WH00', 'UNIT_ID_WH01', 'UNIT_ID_WH02', 'UNIT_ID_WH03','UNIT_ID_X000', 'UNIT_ID_X001', 'UNIT_ID_X0F0', 'UNIT_ID_Y000', 
'UNIT_ID_Y0D0', 'UNIT_ID_Y0G0', 'UNIT_ID_Y0J0', 'UNIT_ID_YCD0','UNIT_ID_YCP0', 'UNIT_ID_YCP1', 'UNIT_ID_YKD0', 'UNIT_ID_YKP0', 
'UNIT_ID_Z000', 'UNIT_ID_ZA01', 'UNIT_ID_ZA02', 'UNIT_ID_ZA03','UNIT_ID_ZA04', 'UNIT_ID_ZD01', 'UNIT_ID_ZD02', 'UNIT_ID_ZE00', 
'UNIT_ID_ZE01', 'UNIT_ID_ZF00', 'UNIT_ID_ZF01', 'UNIT_ID_ZH01','UNIT_ID_ZH02', 'UNIT_ID_ZI01', 'UNIT_ID_ZI02', 'UNIT_ID_ZK00', 
'UNIT_ID_ZK01', 'UNIT_ID_ZK02', 'UNIT_ID_ZK03', 'UNIT_ID_ZK04','UNIT_ID_ZK05', 'UNIT_ID_ZL01', 'UNIT_ID_ZL02', 'UNIT_ID_ZL03', 
'UNIT_ID_ZL04', 'UNIT_ID_ZL05', 'UNIT_ID_ZL06', 'UNIT_ID_ZL07','UNIT_ID_ZL08', 'UNIT_ID_ZL09', 'UNIT_ID_ZL10', 'UNIT_ID_ZL11', 
'UNIT_ID_ZL12', 'UNIT_ID_ZL13', 'UNIT_ID_ZL14', 'UNIT_ID_ZL15','UNIT_ID_ZL16', 'UNIT_ID_ZL17', 'UNIT_ID_ZL18', 'UNIT_ID_ZL19', 
'UNIT_ID_ZL22', 'UNIT_ID_ZL23', 'UNIT_ID_ZL24', 'UNIT_ID_ZL25','UNIT_ID_ZL26', 'UNIT_ID_ZL28', 'UNIT_ID_ZMF0', 'UNIT_ID_ZN00', 
'UNIT_ID_ZN01', 'UNIT_ID_ZP00', 'UNIT_ID_ZP01', 'UNIT_ID_ZP02','UNIT_ID_ZP03', 'UNIT_ID_ZP05', 'UNIT_ID_ZQ00', 'UNIT_ID_ZQ01', 
'UNIT_ID_ZQ02', 'UNIT_ID_ZQ03', 'UNIT_ID_ZQ04', 'UNIT_ID_ZQ05','UNIT_ID_ZQ06', 'UNIT_ID_ZQ07', 'UNIT_ID_ZS00', 'UNIT_ID_ZS01', 
'UNIT_ID_ZS03', 'UNIT_ID_ZS04', 'UNIT_ID_ZT00', 'UNIT_ID_ZT01','UNIT_ID_ZT02', 'UNIT_ID_ZT03', 'UNIT_ID_ZT04', 'UNIT_ID_ZT05', 
'PARENT_UNIT_ID_A000', 'PARENT_UNIT_ID_AA30', 'PARENT_UNIT_ID_B000','PARENT_UNIT_ID_C000', 'PARENT_UNIT_ID_D000', 'PARENT_UNIT_ID_E000', 
'PARENT_UNIT_ID_F000', 'PARENT_UNIT_ID_G000', 'PARENT_UNIT_ID_G100','PARENT_UNIT_ID_G200', 'PARENT_UNIT_ID_GB00', 'PARENT_UNIT_ID_GC00', 
'PARENT_UNIT_ID_GD00', 'PARENT_UNIT_ID_GE00', 'PARENT_UNIT_ID_GF00','PARENT_UNIT_ID_GG00', 'PARENT_UNIT_ID_GH00', 'PARENT_UNIT_ID_GI00', 
'PARENT_UNIT_ID_H000', 'PARENT_UNIT_ID_I000', 'PARENT_UNIT_ID_I100','PARENT_UNIT_ID_I200', 'PARENT_UNIT_ID_I300', 'PARENT_UNIT_ID_J000', 
'PARENT_UNIT_ID_J100', 'PARENT_UNIT_ID_K000', 'PARENT_UNIT_ID_L000','PARENT_UNIT_ID_M000', 'PARENT_UNIT_ID_N000', 'PARENT_UNIT_ID_O000', 
'PARENT_UNIT_ID_P000', 'PARENT_UNIT_ID_P200', 'PARENT_UNIT_ID_Q000','PARENT_UNIT_ID_QA00', 'PARENT_UNIT_ID_QB00', 'PARENT_UNIT_ID_QC00', 
'PARENT_UNIT_ID_QE00', 'PARENT_UNIT_ID_QF00', 'PARENT_UNIT_ID_R000','PARENT_UNIT_ID_RF00', 'PARENT_UNIT_ID_S000', 'PARENT_UNIT_ID_SA00', 
'PARENT_UNIT_ID_SB00', 'PARENT_UNIT_ID_SC00', 'PARENT_UNIT_ID_T000','PARENT_UNIT_ID_U000', 'PARENT_UNIT_ID_V000', 'PARENT_UNIT_ID_V100', 
'PARENT_UNIT_ID_V200', 'PARENT_UNIT_ID_V300', 'PARENT_UNIT_ID_V400','PARENT_UNIT_ID_V500', 'PARENT_UNIT_ID_W000', 'PARENT_UNIT_ID_W100', 
'PARENT_UNIT_ID_W200', 'PARENT_UNIT_ID_WA00', 'PARENT_UNIT_ID_WB00','PARENT_UNIT_ID_WC00', 'PARENT_UNIT_ID_WD00', 'PARENT_UNIT_ID_WE00', 
'PARENT_UNIT_ID_WF00', 'PARENT_UNIT_ID_WG00', 'PARENT_UNIT_ID_WH00','PARENT_UNIT_ID_X000', 'PARENT_UNIT_ID_Y000', 'PARENT_UNIT_ID_Z000', 
'PARENT_UNIT_ID_ZA00', 'PARENT_UNIT_ID_ZE00', 'PARENT_UNIT_ID_ZK00','PARENT_UNIT_ID_ZN00', 'PARENT_UNIT_ID_ZP00', 'PARENT_UNIT_ID_ZQ00', 
'PARENT_UNIT_ID_ZS00', 'PARENT_UNIT_ID_ZT00', 'LEVEL3_UNIT_ID_A000','LEVEL3_UNIT_ID_A001', 'LEVEL3_UNIT_ID_A0B0', 'LEVEL3_UNIT_ID_A0C0',
'LEVEL3_UNIT_ID_A0M0', 'LEVEL3_UNIT_ID_A0T0', 'LEVEL3_UNIT_ID_AA30','LEVEL3_UNIT_ID_AA31', 'LEVEL3_UNIT_ID_AA32', 'LEVEL3_UNIT_ID_B0P0', 
'LEVEL3_UNIT_ID_C000', 'LEVEL3_UNIT_ID_C001', 'LEVEL3_UNIT_ID_C002','LEVEL3_UNIT_ID_C003', 'LEVEL3_UNIT_ID_C004', 'LEVEL3_UNIT_ID_D000', 
'LEVEL3_UNIT_ID_D0D1', 'LEVEL3_UNIT_ID_D0D2', 'LEVEL3_UNIT_ID_D0G0','LEVEL3_UNIT_ID_D0J0', 'LEVEL3_UNIT_ID_DBP0', 'LEVEL3_UNIT_ID_DCD0', 
'LEVEL3_UNIT_ID_DCP0', 'LEVEL3_UNIT_ID_DFD0', 'LEVEL3_UNIT_ID_DFP0','LEVEL3_UNIT_ID_DHD0', 'LEVEL3_UNIT_ID_DHG0', 'LEVEL3_UNIT_ID_DHP0', 
'LEVEL3_UNIT_ID_DKD0', 'LEVEL3_UNIT_ID_DKP0', 'LEVEL3_UNIT_ID_DKP1','LEVEL3_UNIT_ID_E000', 'LEVEL3_UNIT_ID_E0G0', 'LEVEL3_UNIT_ID_E0H0', 
'LEVEL3_UNIT_ID_E0I0', 'LEVEL3_UNIT_ID_E0J0', 'LEVEL3_UNIT_ID_E0P0','LEVEL3_UNIT_ID_E0Q0', 'LEVEL3_UNIT_ID_E0R0', 'LEVEL3_UNIT_ID_F000', 
'LEVEL3_UNIT_ID_F0A0', 'LEVEL3_UNIT_ID_F0F0', 'LEVEL3_UNIT_ID_F0T0','LEVEL3_UNIT_ID_G000', 'LEVEL3_UNIT_ID_G100', 'LEVEL3_UNIT_ID_G101', 
'LEVEL3_UNIT_ID_G102', 'LEVEL3_UNIT_ID_G103', 'LEVEL3_UNIT_ID_G104','LEVEL3_UNIT_ID_G105', 'LEVEL3_UNIT_ID_G106', 'LEVEL3_UNIT_ID_G200', 
'LEVEL3_UNIT_ID_G201', 'LEVEL3_UNIT_ID_G202', 'LEVEL3_UNIT_ID_G203','LEVEL3_UNIT_ID_GA01', 'LEVEL3_UNIT_ID_GA02', 'LEVEL3_UNIT_ID_GA03', 
'LEVEL3_UNIT_ID_GB00', 'LEVEL3_UNIT_ID_GB01', 'LEVEL3_UNIT_ID_GC00','LEVEL3_UNIT_ID_GC01', 'LEVEL3_UNIT_ID_GC02', 'LEVEL3_UNIT_ID_GC03', 
'LEVEL3_UNIT_ID_GD00', 'LEVEL3_UNIT_ID_GD01', 'LEVEL3_UNIT_ID_GD02', 'LEVEL3_UNIT_ID_GE01', 'LEVEL3_UNIT_ID_GE02', 'LEVEL3_UNIT_ID_GE03', 
'LEVEL3_UNIT_ID_GF00', 'LEVEL3_UNIT_ID_GF01', 'LEVEL3_UNIT_ID_GF02', 'LEVEL3_UNIT_ID_GG00', 'LEVEL3_UNIT_ID_GG01', 'LEVEL3_UNIT_ID_GH00', 
'LEVEL3_UNIT_ID_GH01', 'LEVEL3_UNIT_ID_GH02', 'LEVEL3_UNIT_ID_GI00', 'LEVEL3_UNIT_ID_GI01', 'LEVEL3_UNIT_ID_GI02', 'LEVEL3_UNIT_ID_GI03', 
'LEVEL3_UNIT_ID_GI04', 'LEVEL3_UNIT_ID_H000', 'LEVEL3_UNIT_ID_H0G0', 'LEVEL3_UNIT_ID_H0J0', 'LEVEL3_UNIT_ID_HCD0', 'LEVEL3_UNIT_ID_HCP0', 
'LEVEL3_UNIT_ID_I000', 'LEVEL3_UNIT_ID_I0E0', 'LEVEL3_UNIT_ID_I0P0', 'LEVEL3_UNIT_ID_I0S0', 'LEVEL3_UNIT_ID_I100', 'LEVEL3_UNIT_ID_I101', 
'LEVEL3_UNIT_ID_I102', 'LEVEL3_UNIT_ID_I103', 'LEVEL3_UNIT_ID_I104', 'LEVEL3_UNIT_ID_I105', 'LEVEL3_UNIT_ID_I106', 'LEVEL3_UNIT_ID_I200', 
'LEVEL3_UNIT_ID_I201', 'LEVEL3_UNIT_ID_I202', 'LEVEL3_UNIT_ID_I301', 'LEVEL3_UNIT_ID_I302', 'LEVEL3_UNIT_ID_J000', 'LEVEL3_UNIT_ID_J0J0', 
'LEVEL3_UNIT_ID_J100', 'LEVEL3_UNIT_ID_J101', 'LEVEL3_UNIT_ID_J102', 'LEVEL3_UNIT_ID_J103', 'LEVEL3_UNIT_ID_J104', 'LEVEL3_UNIT_ID_K000', 
'LEVEL3_UNIT_ID_K0G0', 'LEVEL3_UNIT_ID_K0J0', 'LEVEL3_UNIT_ID_KCD1', 'LEVEL3_UNIT_ID_KCD2', 'LEVEL3_UNIT_ID_KCD3', 'LEVEL3_UNIT_ID_KCP1', 
'LEVEL3_UNIT_ID_KKD0', 'LEVEL3_UNIT_ID_KKP0', 'LEVEL3_UNIT_ID_L000', 'LEVEL3_UNIT_ID_L0D1', 'LEVEL3_UNIT_ID_L0D2', 'LEVEL3_UNIT_ID_L0D3', 
'LEVEL3_UNIT_ID_L0G0', 'LEVEL3_UNIT_ID_L0J0', 'LEVEL3_UNIT_ID_L0P0', 'LEVEL3_UNIT_ID_L0P3', 'LEVEL3_UNIT_ID_LCD0', 'LEVEL3_UNIT_ID_LCP0', 
'LEVEL3_UNIT_ID_LFD0', 'LEVEL3_UNIT_ID_LFP0', 'LEVEL3_UNIT_ID_LKD0','LEVEL3_UNIT_ID_LKP0', 'LEVEL3_UNIT_ID_LWD1', 'LEVEL3_UNIT_ID_M000', 
'LEVEL3_UNIT_ID_M0A0', 'LEVEL3_UNIT_ID_M0F0', 'LEVEL3_UNIT_ID_M0H0','LEVEL3_UNIT_ID_N000', 'LEVEL3_UNIT_ID_O000', 'LEVEL3_UNIT_ID_O0F0', 
'LEVEL3_UNIT_ID_O0M0', 'LEVEL3_UNIT_ID_P000', 'LEVEL3_UNIT_ID_P0P0','LEVEL3_UNIT_ID_P0T0', 'LEVEL3_UNIT_ID_P101', 'LEVEL3_UNIT_ID_P102', 
'LEVEL3_UNIT_ID_P200', 'LEVEL3_UNIT_ID_P201', 'LEVEL3_UNIT_ID_P202','LEVEL3_UNIT_ID_P203', 'LEVEL3_UNIT_ID_Q000', 'LEVEL3_UNIT_ID_QA00', 
'LEVEL3_UNIT_ID_QA01', 'LEVEL3_UNIT_ID_QA02', 'LEVEL3_UNIT_ID_QA03','LEVEL3_UNIT_ID_QB00', 'LEVEL3_UNIT_ID_QB01', 'LEVEL3_UNIT_ID_QB02', 
'LEVEL3_UNIT_ID_QC00', 'LEVEL3_UNIT_ID_QC01', 'LEVEL3_UNIT_ID_QC02','LEVEL3_UNIT_ID_QC03', 'LEVEL3_UNIT_ID_QD01', 'LEVEL3_UNIT_ID_QD02', 
'LEVEL3_UNIT_ID_QD03', 'LEVEL3_UNIT_ID_QD04', 'LEVEL3_UNIT_ID_QD05','LEVEL3_UNIT_ID_QD06', 'LEVEL3_UNIT_ID_QD07', 'LEVEL3_UNIT_ID_QD08', 
'LEVEL3_UNIT_ID_QE00', 'LEVEL3_UNIT_ID_QE01', 'LEVEL3_UNIT_ID_QE02','LEVEL3_UNIT_ID_QE03', 'LEVEL3_UNIT_ID_QE04', 'LEVEL3_UNIT_ID_QE05', 
'LEVEL3_UNIT_ID_QE06', 'LEVEL3_UNIT_ID_QE07', 'LEVEL3_UNIT_ID_QE08','LEVEL3_UNIT_ID_QE09', 'LEVEL3_UNIT_ID_QF00', 'LEVEL3_UNIT_ID_QF01', 
'LEVEL3_UNIT_ID_QF02', 'LEVEL3_UNIT_ID_QF03', 'LEVEL3_UNIT_ID_QF04','LEVEL3_UNIT_ID_QF06', 'LEVEL3_UNIT_ID_QF07', 'LEVEL3_UNIT_ID_QK01', 
'LEVEL3_UNIT_ID_QK02', 'LEVEL3_UNIT_ID_QK03', 'LEVEL3_UNIT_ID_QK04','LEVEL3_UNIT_ID_QK05', 'LEVEL3_UNIT_ID_QK06', 'LEVEL3_UNIT_ID_QK07', 
'LEVEL3_UNIT_ID_QL01', 'LEVEL3_UNIT_ID_QL02', 'LEVEL3_UNIT_ID_QL04','LEVEL3_UNIT_ID_QL05', 'LEVEL3_UNIT_ID_QL06', 'LEVEL3_UNIT_ID_QL07', 
'LEVEL3_UNIT_ID_QT01', 'LEVEL3_UNIT_ID_QT02', 'LEVEL3_UNIT_ID_QT03','LEVEL3_UNIT_ID_QT04', 'LEVEL3_UNIT_ID_QU01', 'LEVEL3_UNIT_ID_QU02', 
'LEVEL3_UNIT_ID_QU03', 'LEVEL3_UNIT_ID_QU04', 'LEVEL3_UNIT_ID_QU05','LEVEL3_UNIT_ID_QU06', 'LEVEL3_UNIT_ID_QU07', 'LEVEL3_UNIT_ID_QU08', 
'LEVEL3_UNIT_ID_QY01', 'LEVEL3_UNIT_ID_QY02', 'LEVEL3_UNIT_ID_QY03','LEVEL3_UNIT_ID_QY04', 'LEVEL3_UNIT_ID_R000', 'LEVEL3_UNIT_ID_RF00', 
'LEVEL3_UNIT_ID_RF01', 'LEVEL3_UNIT_ID_S000', 'LEVEL3_UNIT_ID_SA00','LEVEL3_UNIT_ID_SA01', 'LEVEL3_UNIT_ID_SB00', 'LEVEL3_UNIT_ID_SB01', 
'LEVEL3_UNIT_ID_SC00', 'LEVEL3_UNIT_ID_SC01', 'LEVEL3_UNIT_ID_SC02','LEVEL3_UNIT_ID_T000', 'LEVEL3_UNIT_ID_T0G0', 'LEVEL3_UNIT_ID_T0J0', 
'LEVEL3_UNIT_ID_TCD1', 'LEVEL3_UNIT_ID_TCD2', 'LEVEL3_UNIT_ID_TCD3','LEVEL3_UNIT_ID_TCP1', 'LEVEL3_UNIT_ID_TKD0', 'LEVEL3_UNIT_ID_TKP0', 
'LEVEL3_UNIT_ID_U000', 'LEVEL3_UNIT_ID_U0D0', 'LEVEL3_UNIT_ID_U0G0','LEVEL3_UNIT_ID_U0J0', 'LEVEL3_UNIT_ID_UCD0', 'LEVEL3_UNIT_ID_UCP0', 
'LEVEL3_UNIT_ID_UCP1', 'LEVEL3_UNIT_ID_UCP2', 'LEVEL3_UNIT_ID_UCP3','LEVEL3_UNIT_ID_UCP4', 'LEVEL3_UNIT_ID_UCP5', 'LEVEL3_UNIT_ID_UCP6', 
'LEVEL3_UNIT_ID_UCP7', 'LEVEL3_UNIT_ID_UCP8', 'LEVEL3_UNIT_ID_V000', 'LEVEL3_UNIT_ID_V100', 'LEVEL3_UNIT_ID_V101', 'LEVEL3_UNIT_ID_V102', 
'LEVEL3_UNIT_ID_V103', 'LEVEL3_UNIT_ID_V104', 'LEVEL3_UNIT_ID_V105', 'LEVEL3_UNIT_ID_V106', 'LEVEL3_UNIT_ID_V200', 'LEVEL3_UNIT_ID_V201', 
'LEVEL3_UNIT_ID_V300', 'LEVEL3_UNIT_ID_V301', 'LEVEL3_UNIT_ID_V401', 'LEVEL3_UNIT_ID_V402', 'LEVEL3_UNIT_ID_V403', 'LEVEL3_UNIT_ID_V404', 
'LEVEL3_UNIT_ID_V500', 'LEVEL3_UNIT_ID_V501', 'LEVEL3_UNIT_ID_V502', 'LEVEL3_UNIT_ID_W000', 'LEVEL3_UNIT_ID_W100', 'LEVEL3_UNIT_ID_W101', 
'LEVEL3_UNIT_ID_W102', 'LEVEL3_UNIT_ID_W200', 'LEVEL3_UNIT_ID_W201','LEVEL3_UNIT_ID_W202', 'LEVEL3_UNIT_ID_WA00', 'LEVEL3_UNIT_ID_WA01', 
'LEVEL3_UNIT_ID_WA02', 'LEVEL3_UNIT_ID_WA03', 'LEVEL3_UNIT_ID_WA04', 'LEVEL3_UNIT_ID_WB00', 'LEVEL3_UNIT_ID_WB01', 'LEVEL3_UNIT_ID_WC00',
'LEVEL3_UNIT_ID_WC01', 'LEVEL3_UNIT_ID_WC02', 'LEVEL3_UNIT_ID_WD00','LEVEL3_UNIT_ID_WD01', 'LEVEL3_UNIT_ID_WD02', 'LEVEL3_UNIT_ID_WE00', 
'LEVEL3_UNIT_ID_WE01', 'LEVEL3_UNIT_ID_WF00', 'LEVEL3_UNIT_ID_WF01','LEVEL3_UNIT_ID_WF02', 'LEVEL3_UNIT_ID_WF03', 'LEVEL3_UNIT_ID_WF04', 
'LEVEL3_UNIT_ID_WG00', 'LEVEL3_UNIT_ID_WG01', 'LEVEL3_UNIT_ID_WG02','LEVEL3_UNIT_ID_WH00', 'LEVEL3_UNIT_ID_WH01', 'LEVEL3_UNIT_ID_WH02',
'LEVEL3_UNIT_ID_WH03', 'LEVEL3_UNIT_ID_X000', 'LEVEL3_UNIT_ID_X001','LEVEL3_UNIT_ID_X0F0', 'LEVEL3_UNIT_ID_Y000', 'LEVEL3_UNIT_ID_Y0D0', 
'LEVEL3_UNIT_ID_Y0G0', 'LEVEL3_UNIT_ID_Y0J0', 'LEVEL3_UNIT_ID_YCD0','LEVEL3_UNIT_ID_YCP0', 'LEVEL3_UNIT_ID_YCP1', 'LEVEL3_UNIT_ID_YKD0', 
'LEVEL3_UNIT_ID_YKP0', 'LEVEL3_UNIT_ID_Z000', 'LEVEL3_UNIT_ID_ZA01', 'LEVEL3_UNIT_ID_ZA02', 'LEVEL3_UNIT_ID_ZA03', 'LEVEL3_UNIT_ID_ZA04', 
'LEVEL3_UNIT_ID_ZD01', 'LEVEL3_UNIT_ID_ZD02', 'LEVEL3_UNIT_ID_ZE00','LEVEL3_UNIT_ID_ZE01', 'LEVEL3_UNIT_ID_ZF00', 'LEVEL3_UNIT_ID_ZF01', 
                                                              'LEVEL3_UNIT_ID_ZH01', 'LEVEL3_UNIT_ID_ZH02', 'LEVEL3_UNIT_ID_ZI01', 'LEVEL3_UNIT_ID_ZI02', 
                                                              'LEVEL3_UNIT_ID_ZK00', 'LEVEL3_UNIT_ID_ZK01', 'LEVEL3_UNIT_ID_ZK02', 'LEVEL3_UNIT_ID_ZK03', 
                                                              'LEVEL3_UNIT_ID_ZK04', 'LEVEL3_UNIT_ID_ZK05', 'LEVEL3_UNIT_ID_ZL01', 'LEVEL3_UNIT_ID_ZL02', 
                                                              'LEVEL3_UNIT_ID_ZL03', 'LEVEL3_UNIT_ID_ZL04', 'LEVEL3_UNIT_ID_ZL05', 'LEVEL3_UNIT_ID_ZL06', 
                                                              'LEVEL3_UNIT_ID_ZL07', 'LEVEL3_UNIT_ID_ZL08', 'LEVEL3_UNIT_ID_ZL09', 'LEVEL3_UNIT_ID_ZL10', 
                                                              'LEVEL3_UNIT_ID_ZL11', 'LEVEL3_UNIT_ID_ZL12', 'LEVEL3_UNIT_ID_ZL13', 'LEVEL3_UNIT_ID_ZL14', 
                                                              'LEVEL3_UNIT_ID_ZL15', 'LEVEL3_UNIT_ID_ZL16', 'LEVEL3_UNIT_ID_ZL17', 'LEVEL3_UNIT_ID_ZL18', 
                                                              'LEVEL3_UNIT_ID_ZL19', 'LEVEL3_UNIT_ID_ZL22', 'LEVEL3_UNIT_ID_ZL23', 'LEVEL3_UNIT_ID_ZL24', 
                                                              'LEVEL3_UNIT_ID_ZL25', 'LEVEL3_UNIT_ID_ZL26', 'LEVEL3_UNIT_ID_ZL28', 'LEVEL3_UNIT_ID_ZMF0', 
                                                              'LEVEL3_UNIT_ID_ZN00', 'LEVEL3_UNIT_ID_ZN01', 'LEVEL3_UNIT_ID_ZP00', 'LEVEL3_UNIT_ID_ZP01', 
                                                              'LEVEL3_UNIT_ID_ZP02', 'LEVEL3_UNIT_ID_ZP03', 'LEVEL3_UNIT_ID_ZP05', 'LEVEL3_UNIT_ID_ZQ00', 
                                                              'LEVEL3_UNIT_ID_ZQ01', 'LEVEL3_UNIT_ID_ZQ02', 'LEVEL3_UNIT_ID_ZQ03', 'LEVEL3_UNIT_ID_ZQ04',
                                                              'LEVEL3_UNIT_ID_ZQ05', 'LEVEL3_UNIT_ID_ZQ06', 'LEVEL3_UNIT_ID_ZQ07', 'LEVEL3_UNIT_ID_ZS00',
                                                              'LEVEL3_UNIT_ID_ZS01', 'LEVEL3_UNIT_ID_ZS03', 'LEVEL3_UNIT_ID_ZS04', 'LEVEL3_UNIT_ID_ZT00', 
                                                              'LEVEL3_UNIT_ID_ZT01', 'LEVEL3_UNIT_ID_ZT02', 'LEVEL3_UNIT_ID_ZT03', 'LEVEL3_UNIT_ID_ZT04', 
                                                              'LEVEL3_UNIT_ID_ZT05', 'LEVEL2_UNIT_ID_A000', 'LEVEL2_UNIT_ID_AA30', 'LEVEL2_UNIT_ID_B000', 
                                                              'LEVEL2_UNIT_ID_C000', 'LEVEL2_UNIT_ID_D000', 'LEVEL2_UNIT_ID_E000', 'LEVEL2_UNIT_ID_F000', 
                                                              'LEVEL2_UNIT_ID_G000', 'LEVEL2_UNIT_ID_G100', 'LEVEL2_UNIT_ID_G200', 'LEVEL2_UNIT_ID_GB00', 
                                                              'LEVEL2_UNIT_ID_GC00', 'LEVEL2_UNIT_ID_GD00', 'LEVEL2_UNIT_ID_GE00', 'LEVEL2_UNIT_ID_GF00', 
                                                              'LEVEL2_UNIT_ID_GG00', 'LEVEL2_UNIT_ID_GH00', 'LEVEL2_UNIT_ID_GI00', 'LEVEL2_UNIT_ID_H000', 
                                                              'LEVEL2_UNIT_ID_I000', 'LEVEL2_UNIT_ID_I100', 'LEVEL2_UNIT_ID_I200', 'LEVEL2_UNIT_ID_I300', 
                                                              'LEVEL2_UNIT_ID_J000', 'LEVEL2_UNIT_ID_J100', 'LEVEL2_UNIT_ID_K000', 'LEVEL2_UNIT_ID_L000', 
                                                              'LEVEL2_UNIT_ID_M000', 'LEVEL2_UNIT_ID_N000', 'LEVEL2_UNIT_ID_O000', 'LEVEL2_UNIT_ID_P000', 
                                                              'LEVEL2_UNIT_ID_P200', 'LEVEL2_UNIT_ID_Q000', 'LEVEL2_UNIT_ID_QA00', 'LEVEL2_UNIT_ID_QB00', 
                                                              'LEVEL2_UNIT_ID_QC00', 'LEVEL2_UNIT_ID_QE00', 'LEVEL2_UNIT_ID_QF00', 'LEVEL2_UNIT_ID_R000', 
                                                              'LEVEL2_UNIT_ID_RF00', 'LEVEL2_UNIT_ID_S000', 'LEVEL2_UNIT_ID_SA00', 'LEVEL2_UNIT_ID_SB00',
                                                              'LEVEL2_UNIT_ID_SC00', 'LEVEL2_UNIT_ID_T000', 'LEVEL2_UNIT_ID_U000', 'LEVEL2_UNIT_ID_V000', 
                                                              'LEVEL2_UNIT_ID_V100', 'LEVEL2_UNIT_ID_V200', 'LEVEL2_UNIT_ID_V300', 'LEVEL2_UNIT_ID_V400',
                                                              'LEVEL2_UNIT_ID_V500', 'LEVEL2_UNIT_ID_W000', 'LEVEL2_UNIT_ID_W100', 'LEVEL2_UNIT_ID_W200', 
                                                              'LEVEL2_UNIT_ID_WA00', 'LEVEL2_UNIT_ID_WB00', 'LEVEL2_UNIT_ID_WC00', 'LEVEL2_UNIT_ID_WD00', 
                                                              'LEVEL2_UNIT_ID_WE00', 'LEVEL2_UNIT_ID_WF00', 'LEVEL2_UNIT_ID_WG00', 'LEVEL2_UNIT_ID_WH00', 
                                                              'LEVEL2_UNIT_ID_X000', 'LEVEL2_UNIT_ID_Y000', 'LEVEL2_UNIT_ID_Z000', 'LEVEL2_UNIT_ID_ZA00', 
                                                              'LEVEL2_UNIT_ID_ZE00', 'LEVEL2_UNIT_ID_ZK00', 'LEVEL2_UNIT_ID_ZN00', 'LEVEL2_UNIT_ID_ZP00', 
                                                              'LEVEL2_UNIT_ID_ZQ00', 'LEVEL2_UNIT_ID_ZS00', 'LEVEL2_UNIT_ID_ZT00', 'LEVEL1_UNIT_ID_AA00',
                                                              'LEVEL1_UNIT_ID_G000', 'LEVEL1_UNIT_ID_N000', 'LEVEL1_UNIT_ID_Q000', 'LEVEL1_UNIT_ID_R000',
                                                              'LEVEL1_UNIT_ID_S000', 'LEVEL1_UNIT_ID_V000', 'LEVEL1_UNIT_ID_W000', 'LEVEL1_UNIT_ID_Z000', 
                                                              'interval_year_y', 'promotion_x', 'promotion_y', 'promotion_total', '3year_promotion', '3_5year_promotion',
                                                              '5up_year_promotion', '3year_promotion_new', '3_5year_promotion_new', '5up_year_promotion_new', 'ENTER_DATE_year',
                                                              'ENTER_DATE_month', 'ENTER_DATE_day', 'START_DATE_year', 'START_DATE_month', 'START_DATE_day', 'END_DATE_YEAR', 
                                                              'END_DATE_MONTH', 'END_DATE_DATE', 'TITLE_DATE_year', 'TITLE_DATE_month', 'TITLE_DATE_day',  
                                                              '2008/12', '2009/01', '2009/02', '2009/03', '2009/04', '2009/05', '2009/06', '2009/07', '2009/08', '2009/09',
                                                              '2009/10', '2009/11', '2009/12', '2010/01', '2010/02', '2010/03', '2010/04', '2010/05', '2010/06', '2010/07',
                                                              '2010/08', '2010/09', '2010/10', '2010/11', '2010/12', '2011/01', '2011/02', '2011/03', '2011/04', '2011/05', 
                                                              '2011/06', '2011/07', '2011/08', '2011/09', '2011/10', '2011/11', '2011/12', '2012/01', '2012/02', '2012/03', 
                                                              '2012/04', '2012/05', '2012/06', '2012/07', '2012/08', '2012/09', '2012/10', '2012/11', '2012/12', '2013/01',
                                                              '2013/02', '2013/03', '2013/04', '2013/05', '2013/06', '2013/07', '2013/08', '2013/09', '2013/10', '2013/11', 
                                                              '2013/12', '2014/01', '2014/02', '2014/03', '2014/04', '2014/05', '2014/06', '2014/07', '2014/08', '2014/09', 
                                                              '2014/10', '2014/11', '2014/12', '2015/01', '2015/02', '2015/03', '2015/04', '2015/05', '2015/06', '2015/07', 
                                                              '2015/08', '2015/09', '2015/10', '2015/11', '2015/12', '2016/01', '2016/02', '2016/03', '2016/04', '2016/05', 
                                                              '2016/06', '2016/07', '2016/08', '2016/09', '2016/10', '2016/11', '2016/12', '2017/01', '2017/02', '2017/03',
                                                              '2017/04', '2017/05', '2017/06', '2017/07', '2017/08', '2017/09', '2017/10', '2017/11', '2017/12', '2018/01', 
                                                              '2018/02', '2018/03', '2018/04', '2018/05', '2018/06', '2018/07', '2018/08', '2018/09', '2018/10', '2018/11', 
                                                              '2018/12', '2019/01', '2019/02', '2019/03', '2019/04', '2019/05', '2019/06', '2019/07', '2019/08', '2019/09', 
                                                              '2019/10', '2019/11', '2019/12', '2020/01', '2020/02', '2020/03', '2020/04', '2020/05', '2020/06', '2020/07', 
                                                              '2020/08', '2020/09', '2020/10', '2020/11', '2020/12', '2021/01', '2021/02', '2021/03', '2021/04', '2021/05', 
                                                              '2021/06', '2021/07', '2021/08', '2021/09', '2021/10', '2021/11', '2021/12', '2022/01', '2022/02', '2022/03',
                                                              '2022/04', '2022/05', '2022/06', '2022/07', '2022/08', '2022/09', '2022/10', '2022/11', '2022/12', '2023/01', 
                                                              '2023/02', '2023/03', '2023/04', '2023/05', '2023/06', '2023/07', '2023/08', '2023/09', '2023/10', '2023/11', 
                                                              '2023/12', '2024/01', '2024/02', '2024/03', '2024/04', '2024/05', '2024/06', '2024/07', '2024/08', '2024/09', '2024/10', '2024/11', 'YYYY-NO', 'ABSN_DAY']]

print (X_new_employee)
# 使用模型進行預測，直接使用 predict 函數來獲取離職機率
predicted_prob = model.predict(X_new_employee)

# 輸出該員工的離職概率
print(f"New Employee Attrition Probability: {predicted_prob[0:]}")

# 將離職機率加入到 DataFrame 中
X_new_employee['Attrition_Probability'] = predicted_prob

# 將結果輸出到 CSV 檔案
X_new_employee.to_csv('X_new_employee.csv', encoding='utf8', index=False)


# In[78]:


df_attrition_ped_3 = X_new_employee

# 假設此時 DataFrame 名稱改為 X_new_employee
for column, le in label_encoders.items():
    if column in df_attrition_ped_3.columns:
        df_attrition_ped_3[column] = le.inverse_transform(df_attrition_ped_3[column].astype(int))
        
df_attrition_ped_3 = df_attrition_ped_3.reset_index(drop=True)

df_attrition_ped_3



# In[79]:


print(df_attrition_ped_3.isna().sum())


# In[ ]:





# In[ ]:





# In[80]:


##所有全台員工
X_new_employee = df_attrition_ped_3.sort_values(by='Attrition_Probability', ascending=False)
X_new_employee


# In[ ]:





# In[81]:


##幕僚
X_new_employee = X_new_employee[~X_new_employee['DEPT_ID'].isin([
    'L0G0', 'L0J0', 'QL01', 'QL02', 'L0P3', 'QL05', 'QL06', 
    'L0D3', 'QC03', 'QC01', 'QC02', 'D0G0', 'D0J0', 'QD01', 
    'QD02', 'QD03', 'QD04', 'QD05', 'QD06', 'QE01', 'QE02', 
    'QE03', 'QE04', 'QE05', 'QE09', 'QE06', 'QE07', 'QE08', 
    'QF01', 'QF02', 'QF03', 'QF04', 'QF05', 'QF06', 'QF07', 
    'Y0G0', 'Y0J0', 'QY01', 'QY02', 'QY03', 'QY04', 'K0G0', 
    'K0J0', 'QK01', 'QK02', 'QK05', 'QK07', 'QK03', 'QK04', 
    'QK06', 'H0G0', 'H0J0', 'HCP0', 'HCD0'
])]

X_new_employee = X_new_employee[(X_new_employee['DEPT_ID'] != 'R000') & (X_new_employee['CHANGE_TYPE'] != 99) &
                                (X_new_employee['EMP_NO'] != 113030025)]


# 顯示更新後的 DataFrame
X_new_employee


# In[82]:


# 將欄位名稱轉換為列表並打印
column_list = X_new_employee.columns.tolist()
for column in column_list:
    print(column)


# In[83]:


X_new_employee.to_excel('X_new_employee_result.xlsx')


# In[84]:


import re

# 使用正則表達式過濾 EMP_NO 以 "113" 或 "112" 開頭的行
filtered_df = X_new_employee[X_new_employee['EMP_NO'].astype(str).str.contains(r'^11[23]', regex=True)]

# 顯示過濾後的結果
print(filtered_df)


# In[85]:


filtered_df.to_excel('新人.xlsx')


# In[86]:


import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# 獲取特徵重要性
feature_importances = model.feature_importance(importance_type='split')

# 計算特徵重要性佔比（百分比）
total_importance = feature_importances.sum()
feature_importance_percent = (feature_importances / total_importance) * 100

# 將特徵名稱與其對應的重要性百分比整合到 DataFrame 中
feature_importance_df = pd.DataFrame({
    'Feature': X.columns,       # 特徵名稱
    'Importance (%)': feature_importance_percent  # 特徵重要性百分比
})

# 根據重要性百分比排序並選取前 50 個特徵
top_50_features = feature_importance_df.sort_values(by='Importance (%)', ascending=False).head(50)

# 顯示前 50 個特徵的重要性百分比
print(top_50_features)

# 可視化前 50 個特徵的重要性百分比
plt.figure(figsize=(10, 10))
sns.barplot(x='Importance (%)', y='Feature', data=top_50_features)
plt.title('Top 50 Feature Importance (Percentage) from LightGBM')
plt.show()


# In[ ]:





# In[88]:


# 假設 df_attrition_ped_3 和 df_test 長度相同
df_attrition_ped_3['top_feature_1'] = ""
df_attrition_ped_3['top_feature_2'] = ""
df_attrition_ped_3['top_feature_3'] = ""
df_attrition_ped_3['top_feature_4'] = ""

# 用 for 迴圈逐一處理每一個樣本
for i in range(len(df_test)):
    print(f"Sample {i+1}:")
    
    # 取得該樣本的 SHAP 值
    sample_shap_value = shap_values[1][i]

    # 計算該樣本的 SHAP 值的絕對值
    shap_importance = np.abs(sample_shap_value)

    # 排序並取得前三名特徵的索引
    top_indices = np.argsort(shap_importance)[-4:][::-1]  # 取前三名索引

    # 提取前三名特徵名稱
    top_features = df_test.columns[top_indices]
    
    # 將前三名特徵名稱列印出來
    print("前三名特徵:", top_features)

    # 將前三名特徵分別存入 df_attrition_ped_3 中
    df_attrition_ped_3.at[i, 'top_feature_1'] = top_features[0]
    df_attrition_ped_3.at[i, 'top_feature_2'] = top_features[1]
    df_attrition_ped_3.at[i, 'top_feature_3'] = top_features[2]
    df_attrition_ped_3.at[i, 'top_feature_4'] = top_features[3]

# 顯示更新後的 DataFrame
df_attrition_ped_3
df_attrition_ped_3_feature = df_attrition_ped_3
df_attrition_ped_3_feature.to_csv('df_attrition_ped_3_feature.csv',encoding='utf8')
df_attrition_ped_3_feature


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:


'''
import pandas as pd
import matplotlib.pyplot as plt

# 使用百分比標籤
bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
labels = ['10%', '20%', '30%', '40%', '50%', '60%', '70%', '80%', '90%', '100%']

# 使用 cut 將數據分箱
X_new_employee['Attrition_Bins'] = pd.cut(X_new_employee['Attrition_Probability'], bins=bins, labels=labels, include_lowest=True)

# 計算每個區間的數量
bin_counts = X_new_employee['Attrition_Bins'].value_counts().sort_index()

# 繪製長條圖
plt.figure(figsize=(10, 6))
bars = bin_counts.plot(kind='bar', color='skyblue')

# 加入數字標籤
for bar in bars.patches:
    bars.annotate(format(bar.get_height(), '.0f'),  # 數字格式為整數
                  (bar.get_x() + bar.get_width() / 2, bar.get_height()),  # 標籤位置
                  ha='center', va='bottom', fontsize=10)  # 標籤對齊方式與字體大小

plt.title('Attrition Probability Distribution')
plt.xlabel('Attrition Probability Range')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()
'''


# In[ ]:


'''
V301 = X_new_employee[X_new_employee['DEPT_ID'].isin([
    'V301', 'V300'])]

# 使用百分比標籤
bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
labels = ['10%', '20%', '30%', '40%', '50%', '60%', '70%', '80%', '90%', '100%']

# 使用 cut 將數據分箱
V301['Attrition_Bins'] = pd.cut(V301['Attrition_Probability'], bins=bins, labels=labels, include_lowest=True)

# 計算每個區間的數量
bin_counts = V301['Attrition_Bins'].value_counts().sort_index()

# 繪製長條圖
plt.figure(figsize=(10, 6))
bars = bin_counts.plot(kind='bar', color='skyblue')

# 加入數字標籤
for bar in bars.patches:
    bars.annotate(format(bar.get_height(), '.0f'),  # 數字格式為整數
                  (bar.get_x() + bar.get_width() / 2, bar.get_height()),  # 標籤位置
                  ha='center', va='bottom', fontsize=10)  # 標籤對齊方式與字體大小

plt.title('Attrition Probability Distribution')
plt.xlabel('Attrition Probability Range')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()
'''


# In[ ]:


import pandas as pd

# 後勤本部
logistics_df = df_attrition_ped_3_feature[df_attrition_ped_3_feature['DEPT_ID'].isin([
    'S000','F000','E000','SC00','E0H0', 'E0I0', 'E0Q0', 'E0R0', 'F0F0', 'F0A0', 'F0T0', 'SC01', 'SC02'
])]

it_df = df_attrition_ped_3_feature[df_attrition_ped_3_feature['DEPT_ID'].isin([
    'V000','V300','V500','V301', 'V401', 'V402', 'V403', 'V404', 'V501', 'V502'
])]

logistics_planning_df = df_attrition_ped_3_feature[df_attrition_ped_3_feature['DEPT_ID'].isin([
    'WH00','WG00','WF00','W000','WA00','WA01', 'WA02', 'WA03', 'WF02', 'WF04', 'WH01', 'WH02', 'WH03', 'WG01', 'WG02'
])]
#總經理室
general_office_df = df_attrition_ped_3_feature[df_attrition_ped_3_feature['DEPT_ID'].isin([
    'C000','A000','X000','J100','C005', 'C004', 'J104', 'J102', 'X001', 'A0B0', 'A0C0'
])]

sales_department_df = df_attrition_ped_3_feature[df_attrition_ped_3_feature['DEPT_ID'].isin([
    'GI00','GH00','GG00','GF00','G000','GE01', 'GE02', 'GE03', 'GF01', 'GF02', 'GG01', 'GH01', 'GH02', 'GI01', 'GI02', 'GI03', 'GI04', 'GC01'
])]

distribution_center_df = df_attrition_ped_3_feature[df_attrition_ped_3_feature['DEPT_ID'].isin([
    'Y000', 'K000', 'D000', 'L000', 'QE00', 'Z000', 'QC00', 'N000', 'H000', 'QF00'
])]

columns_to_keep = ['EMP_NO', 'EMP_NAME', 'Attrition_Probability','top_feature_1','top_feature_2','top_feature_3','top_feature_4']

with pd.ExcelWriter('一級單位_GBM.xlsx') as writer:
    # 只保留指定的四個欄位
    df_attrition_ped_3_feature[columns_to_keep].to_excel(writer, sheet_name='總表', index=False)
    logistics_df[columns_to_keep].to_excel(writer, sheet_name='後勤本部', index=False)
    it_df[columns_to_keep].to_excel(writer, sheet_name='資訊本部', index=False)
    logistics_planning_df[columns_to_keep].to_excel(writer, sheet_name='物流企劃本部', index=False)
    general_office_df[columns_to_keep].to_excel(writer, sheet_name='總經理室', index=False)
    sales_department_df[columns_to_keep].to_excel(writer, sheet_name='營業本部', index=False)
    distribution_center_df[columns_to_keep].to_excel(writer, sheet_name='物流運營及DC', index=False)


# In[ ]:


'''
import pandas as pd

# 讀取 Excel 文件
file_path = '一級單位.xlsx'
sheets = pd.read_excel(file_path, sheet_name=['總表', '後勤本部', '資訊本部', '物流企劃本部', '總經理室', '營業本部', '物流運營及DC'])

# 假設 '總表' 有一個唯一標識的欄位叫 'EMP_NO'
main_sheet = sheets['總表']['EMP_NO']

# 將其他 6 個 sheet 合併為一個 DataFrame
other_sheets = pd.concat([sheets[sheet]['EMP_NO'] for sheet in ['後勤本部', '資訊本部', '物流企劃本部', '總經理室', '營業本部', '物流運營及DC']], ignore_index=True)

# 查找出現在 '總表' 中但不在其他 6 張 sheet 中的人
missing_people = main_sheet[~main_sheet.isin(other_sheets)]

# 顯示結果
print("總表中但不在其他 6 張 sheet 中的人：")
print(missing_people)
'''


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




