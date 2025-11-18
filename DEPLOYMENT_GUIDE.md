# 🚀 Deployment Guide - Data Science Dashboard

## 📋 Overview

Your dashboard is ready to deploy! This guide covers multiple deployment options.

---

## ✅ Pre-Deployment Checklist

### 1. Create requirements.txt
```txt
streamlit>=1.28.0
pandas>=2.0.0
plotly>=5.17.0
scikit-learn>=1.3.0
scipy>=1.11.0
numpy>=1.24.0
```

Save this as `requirements.txt` in your project root.

### 2. Verify Files
Make sure you have:
- ✅ `app.py` (main application)
- ✅ `requirements.txt` (dependencies)
- ✅ `src/` folder (all modules)
- ✅ `data/sample_data.csv` (sample dataset)
- ✅ `.gitignore` (optional but recommended)

### 3. Create .gitignore (Optional)
```
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
*.so
*.egg
*.egg-info/
dist/
build/
.venv/
venv/
.env
.DS_Store
```

---

## 🌐 Option 1: Streamlit Community Cloud (FREE & EASIEST)

**Best for:** Quick deployment, sharing with others, portfolio

### Steps:

#### 1. Push to GitHub
```bash
# Initialize git (if not already)
git init

# Add files
git add .

# Commit
git commit -m "Data Science Dashboard - Phase 3 Complete"

# Create GitHub repo and push
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git branch -M main
git push -u origin main
```

#### 2. Deploy on Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **"New app"**
4. Select your repository
5. Set:
   - **Main file path:** `app.py`
   - **Python version:** 3.10 or higher
6. Click **"Deploy"**

#### 3. Wait for Deployment
- Takes 2-5 minutes
- You'll get a public URL like: `https://your-app.streamlit.app`

### ✅ Pros:
- ✅ Completely free
- ✅ Easy to set up (5 minutes)
- ✅ Automatic updates from GitHub
- ✅ HTTPS included
- ✅ No server management

### ⚠️ Limitations:
- Limited resources (1GB RAM)
- Public by default
- Sleeps after inactivity

---

## 🐳 Option 2: Docker Deployment

**Best for:** Self-hosting, production environments

### 1. Create Dockerfile
```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 8501

# Health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Run app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### 2. Create docker-compose.yml (Optional)
```yaml
version: '3.8'

services:
  dashboard:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./data:/app/data
    environment:
      - STREAMLIT_SERVER_PORT=8501
      - STREAMLIT_SERVER_ADDRESS=0.0.0.0
    restart: unless-stopped
```

### 3. Build and Run
```bash
# Build image
docker build -t data-dashboard .

# Run container
docker run -p 8501:8501 data-dashboard

# Or with docker-compose
docker-compose up -d
```

### 4. Access
Open `http://localhost:8501` or `http://YOUR_SERVER_IP:8501`

---

## ☁️ Option 3: Cloud Platforms

### A. Heroku

**1. Create Procfile:**
```
web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

**2. Create setup.sh:**
```bash
mkdir -p ~/.streamlit/

echo "\
[server]\n\
headless = true\n\
port = $PORT\n\
enableCORS = false\n\
\n\
" > ~/.streamlit/config.toml
```

**3. Deploy:**
```bash
heroku create your-app-name
git push heroku main
```

### B. AWS EC2

**1. Launch EC2 instance** (t2.micro for free tier)

**2. SSH into instance:**
```bash
ssh -i your-key.pem ubuntu@your-ec2-ip
```

**3. Install dependencies:**
```bash
sudo apt update
sudo apt install python3-pip
pip3 install -r requirements.txt
```

**4. Run with nohup:**
```bash
nohup streamlit run app.py --server.port=8501 &
```

**5. Configure security group** to allow port 8501

### C. Google Cloud Run

**1. Build container:**
```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/dashboard
```

**2. Deploy:**
```bash
gcloud run deploy dashboard \
  --image gcr.io/PROJECT_ID/dashboard \
  --platform managed \
  --port 8501
```

### D. Azure Web Apps

**1. Create Web App:**
```bash
az webapp create --resource-group myResourceGroup \
  --plan myAppServicePlan --name myDashboard \
  --runtime "PYTHON|3.10"
```

**2. Deploy:**
```bash
az webapp up --name myDashboard
```

---

## 🔒 Option 4: Private/Secure Deployment

### Add Authentication

**1. Install streamlit-authenticator:**
```bash
pip install streamlit-authenticator
```

**2. Add to app.py:**
```python
import streamlit_authenticator as stauth

# At the top of main()
names = ['John Doe', 'Jane Smith']
usernames = ['jdoe', 'jsmith']
passwords = ['password123', 'password456']  # Use hashed passwords in production

hashed_passwords = stauth.Hasher(passwords).generate()

authenticator = stauth.Authenticate(
    names, usernames, hashed_passwords,
    'dashboard_cookie', 'signature_key', cookie_expiry_days=30
)

name, authentication_status, username = authenticator.login('Login', 'main')

if authentication_status:
    authenticator.logout('Logout', 'main')
    st.write(f'Welcome *{name}*')
    # Your app code here
elif authentication_status == False:
    st.error('Username/Password is incorrect')
elif authentication_status == None:
    st.warning('Please enter your username and password')
```

---

## 📊 Performance Optimization

### 1. Enable Caching
Already implemented in the code with `@st.cache_data` and `@st.cache_resource`

### 2. Optimize Data Loading
```python
# For large datasets
@st.cache_data
def load_large_data():
    return pd.read_csv('large_file.csv', nrows=100000)  # Sample first 100k rows
```

### 3. Use Streamlit Config
Create `.streamlit/config.toml`:
```toml
[server]
maxUploadSize = 200
enableCORS = false
enableXsrfProtection = true

[browser]
gatherUsageStats = false

[theme]
primaryColor = "#2E86AB"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"
```

---

## 🔍 Monitoring & Maintenance

### 1. Health Checks
Add to app.py:
```python
# Health check endpoint
if st.query_params.get("health") == "check":
    st.write("OK")
    st.stop()
```

### 2. Error Logging
```python
import logging

logging.basicConfig(
    filename='app.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
```

### 3. Usage Analytics
- Use Streamlit Cloud analytics (built-in)
- Or integrate Google Analytics
- Or use custom logging

---

## 🎯 Deployment Comparison

| Feature | Streamlit Cloud | Docker | Heroku | AWS/GCP/Azure |
|---------|----------------|--------|--------|---------------|
| **Cost** | Free | Server cost | $7/mo | Variable |
| **Setup Time** | 5 min | 15 min | 20 min | 30+ min |
| **Difficulty** | Easy | Medium | Medium | Hard |
| **Scalability** | Limited | High | Medium | Very High |
| **Custom Domain** | Yes | Yes | Yes | Yes |
| **HTTPS** | Included | Manual | Included | Manual |
| **Best For** | Portfolio | Production | Startups | Enterprise |

---

## 🚀 Recommended Deployment Path

### For Portfolio/Demo:
1. ✅ **Streamlit Community Cloud** (easiest, free)
2. Add to resume/portfolio with live link
3. Share with potential employers

### For Production:
1. Start with **Docker** on a VPS
2. Add authentication
3. Set up monitoring
4. Scale as needed

### For Enterprise:
1. Deploy on **AWS/GCP/Azure**
2. Use Kubernetes for orchestration
3. Implement full security
4. Set up CI/CD pipeline

---

## 📝 Post-Deployment Checklist

After deployment, verify:
- [ ] App loads without errors
- [ ] Sample data loads successfully
- [ ] All tabs are accessible
- [ ] Charts render correctly
- [ ] Data quality assessment works
- [ ] ML model training works
- [ ] AutoML comparison works
- [ ] Export functions work
- [ ] Mobile responsive (if needed)
- [ ] Performance is acceptable
- [ ] Error handling works
- [ ] Security measures in place (if needed)

---

## 🆘 Troubleshooting

### Issue: "Module not found"
**Solution:** Ensure all dependencies in `requirements.txt`

### Issue: "Port already in use"
**Solution:** Change port in command:
```bash
streamlit run app.py --server.port=8502
```

### Issue: "Memory error"
**Solution:** 
- Reduce data size
- Implement sampling
- Upgrade server resources

### Issue: "Slow performance"
**Solution:**
- Enable caching
- Optimize data loading
- Use data sampling for large datasets

---

## 📚 Additional Resources

- [Streamlit Deployment Docs](https://docs.streamlit.io/streamlit-community-cloud/get-started)
- [Docker Documentation](https://docs.docker.m)