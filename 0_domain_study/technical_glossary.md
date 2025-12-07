# Technical Glossary

This glossary defines key terms used throughout the NBA Injury Risk Prediction Project.  
It includes statistical concepts, sports science terminology, feature definitions, and modeling vocabulary to ensure clarity and consistency.

---

## 1. Basketball & Schedule Terminology

### **Back-to-Back (B2B)**

Two games played on consecutive days. A common source of fatigue.

### **3-in-4**

Three games played within four days. Used as a workload intensity indicator.

### **5-in-7**

Five games within seven days. Represents a high-density schedule period.

### **Rest Days**

Number of days between games. A larger value typically indicates more recovery time.

### **Travel Miles**

Approximate distance between consecutive arenas, computed using geographic coordinates.

### **Average Leg Miles (avg_leg_miles)**

Mean distance covered per trip during a road sequence. Captures repeated travel strain.

### **Road Trip**

A sequence of consecutive away games without returning to home base.

---

## 2. Injury & Health Terminology

### **Injury Event**

A recorded instance where a player misses a game due to injury, based on public logs.

### **Next-7-Day Injury**

A binary label indicating whether a player incurs an injury within the seven days following a given game.

### **Prior Injuries (1-year / 3-year)**

Counts of injury events in the past 365 days or past three years. Strong predictors of future injury.

### **Chronic Injury Load**

Long-term accumulated injury exposure (career injury count).

### **Acute Load**

Recent exposure to games or workload, typically within a short window.

### **Acute–Chronic Load Ratio (ACLR)**

A concept from sports science comparing short-term load to long-term load.  
We approximate this via short-term games vs. season games, since direct load data is unavailable.

---

## 3. Player Characteristics

### **Height (height_in)**

Player height in inches.

### **Weight (weight_lb)**

Player weight in pounds.

### **BMI-like Proxy (bmi_like)**

A calculated variable approximating body mass index using available measures.

### **Experience**

Number of years the player has spent in the league.

### **Position / Position Cluster**

Categorizat
