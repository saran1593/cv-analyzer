import streamlit as st
import pdfplumber
import docx
import os
import json
from groq import Groq
import tempfile
import base64
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from typing import Dict, List, Optional, Tuple


GROQ_API_KEY = os.getenv("GROQ_KEY")

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #4a5568;
        margin-top: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem;
    }
    .improvement-card {
        background-color: #f7fafc;
        border-left: 4px solid #4299e1;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .skill-tag {
        display: inline-block;
        background-color: #e2e8f0;
        padding: 0.25rem 0.75rem;
        margin: 0.25rem;
        border-radius: 15px;
        font-size: 0.875rem;
    }
    .strength-tag {
        background-color: #c6f6d5;
        color: #22543d;
    }
    .weakness-tag {
        background-color: #fed7d7;
        color: #742a2a;
    }
    .job-match-tag {
        background-color: #bee3f8;
        color: #2a4365;
    }
    .stButton button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 5px;
    }
    .download-btn {
        background: linear-gradient(90deg, #48bb78 0%, #38a169 100%) !important;
    }
    .success-badge {
        display: inline-block;
        background-color: #48bb78;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 15px;
        font-size: 0.875rem;
        margin-left: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

class ResumeAnalyzer:
    def __init__(self, api_key: str):
        """Initialize the Groq client with API key"""
        self.client = Groq(api_key=api_key)
        self.analysis = {}

    def extract_text_from_file(self, uploaded_file) -> Optional[str]:
        """Extract text from uploaded resume file (PDF or DOCX)"""
        try:
            text = ""

            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            if uploaded_file.name.lower().endswith('.pdf'):
                with pdfplumber.open(tmp_path) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"

            elif uploaded_file.name.lower().endswith(('.docx', '.doc')):
                doc = docx.Document(tmp_path)
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"

            os.unlink(tmp_path)

            return text.strip() if text else None

        except Exception as e:
            st.error(f"Error extracting text: {str(e)}")
            return None

    def analyze_resume_with_ai(self, resume_text: str) -> Dict:
        """Send resume text to AI model for comprehensive analysis"""

        prompt = f"""
Analyze the following resume text comprehensively and provide structured JSON output:

{resume_text}

Provide analysis in the following JSON structure:
{{
  "summary": "Brief summary of the candidate",
  "skills": {{
    "technical": ["skill1", "skill2"],
    "soft": ["skill1", "skill2"],
    "tools": ["tool1", "tool2"]
  }},
  "strengths": ["strength1", "strength2", "strength3"],
  "weaknesses": ["weakness1", "weakness2", "weakness3"],
  "job_role_recommendations": [
    {{
      "role": "Job Role Name",
      "match_percentage": 85,
      "reason": "Why this role fits"
    }}
  ],
  "improvement_suggestions": [
    {{
      "area": "Area to improve",
      "suggestion": "Detailed suggestion",
      "priority": "high"
    }}
  ],
  "experience_summary": "Summary of work experience",
  "education_summary": "Summary of education"
}}

Return ONLY a valid JSON object.
Do NOT include explanations, markdown, comments, or text outside the JSON.
Start your response with {{ and end with }}.
"""

        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are an expert resume analyzer. Provide accurate insights in strict JSON format only."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=2000
            )

            raw_content = response.choices[0].message.content.strip()

            # 🔎 Debug: show raw AI output in Streamlit
            st.write("🔎 Raw AI Response:")
            st.code(raw_content)

            if not raw_content:
                raise ValueError("AI returned an empty response")

            # 🧠 Extract JSON if extra text exists
            start = raw_content.find("{")
            end = raw_content.rfind("}") + 1

            if start == -1 or end == -1:
                raise ValueError("No JSON object found in AI response")

            json_text = raw_content[start:end]

            analysis_result = json.loads(json_text)

            self.analysis = analysis_result
            return analysis_result

        except json.JSONDecodeError as je:
            st.error("❌ Failed to parse AI response as JSON.")
            st.exception(je)
            return {}

        except Exception as e:
            st.error("❌ Error analyzing resume with AI.")
            st.exception(e)
            return {}

    def generate_improved_resume_summary(self) -> str:
        """Generate an improved resume summary based on analysis"""
        if not self.analysis:
            return ""

        prompt = f"""
Based on the following resume analysis, generate an improved professional summary:

{json.dumps(self.analysis, indent=2)}

Create a compelling professional summary that:
1. Highlights key strengths
2. Addresses weaknesses
3. Is tailored for recommended job roles
4. Uses professional, concise language
5. Includes measurable achievements

Provide only the improved summary text.
"""

        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are an expert resume writer."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4,
                max_tokens=500
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            st.error(f"Error generating improved summary: {str(e)}")
            return ""
            
        prompt = f"""
        Based on the following resume analysis, generate an improved professional summary:
        
        {json.dumps(self.analysis, indent=2)}
        
        Create a compelling professional summary that:
        1. Highlights key strengths
        2. Addresses weaknesses
        3. Is tailored for recommended job roles
        4. Uses professional, concise language
        5. Includes measurable achievements
        
        Provide only the improved summary text.
        """
        
        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are an expert resume writer."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4,
                max_tokens=500
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            st.error(f"Error generating improved summary: {str(e)}")
            return ""

def create_dashboard():
    """Main dashboard layout and functionality"""
    
    st.markdown('<h1 class="main-header">📄 AI Resume Analyzer</h1>', unsafe_allow_html=True)
    st.markdown("### Upload your resume and get instant AI-powered insights for your career growth")
    
    with st.sidebar:
        st.markdown("## 📁 Upload Resume")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['pdf', 'docx', 'doc'],
            help="Supported formats: PDF, DOCX"
        )
        
        use_sample = st.checkbox("Use sample resume for demo", value=False)
        
        st.markdown("---")
        
        if 'analysis_result' not in st.session_state:
            st.session_state.analysis_result = None
        if 'resume_text' not in st.session_state:
            st.session_state.resume_text = ""
        if 'improved_summary' not in st.session_state:
            st.session_state.improved_summary = ""
        
        if GROQ_API_KEY and GROQ_API_KEY != "YOUR_GROQ_API_KEY_HERE":
            analyze_clicked = st.button("🚀 Analyze Resume", type="primary", use_container_width=True)
        else:
            st.error("API Key not configured")
            analyze_clicked = False
    
    if not GROQ_API_KEY or GROQ_API_KEY == "YOUR_GROQ_API_KEY_HERE":
        st.error("""
        ## ⚠️ Configuration Required
        
        Please set your Groq API key in the code:
        
        1. Open the Python file
        2. Find the line: `GROQ_API_KEY = "YOUR_GROQ_API_KEY_HERE"`
        3. Replace with your actual API key: `GROQ_API_KEY = "your-actual-api-key-here"`
        4. Save and restart the application
        
        Get your API key from: https://console.groq.com
        """)
        return
    
    if use_sample:
        sample_resume = """
        John Doe
        Senior Software Engineer
        Contact: john.doe@email.com | (123) 456-7890 | LinkedIn: linkedin.com/in/johndoe
        
        PROFESSIONAL SUMMARY:
        Results-driven Software Engineer with 5+ years of experience in full-stack development.
        Specialized in building scalable web applications using modern technologies.
        Proven track record of delivering high-quality software solutions.
        
        TECHNICAL EXPERIENCE:
        Senior Software Engineer at TechInnovators Inc. (2021-Present)
        • Led development of a microservices-based SaaS platform serving 50,000+ users
        • Reduced API response time by 60% through optimization and caching strategies
        • Implemented CI/CD pipeline reducing deployment time from 2 hours to 15 minutes
        • Mentored 3 junior developers and conducted code reviews
        
        Software Developer at DigitalSolutions LLC (2019-2021)
        • Developed RESTful APIs using Python FastAPI and Django REST Framework
        • Built responsive frontend interfaces with React.js and TypeScript
        • Integrated third-party payment systems increasing transaction success rate by 25%
        • Collaborated in Agile/Scrum environment with bi-weekly sprints
        
        EDUCATION:
        Master of Science in Computer Science
        Stanford University (2017-2019)
        
        Bachelor of Engineering in Computer Engineering
        MIT (2013-2017)
        
        TECHNICAL SKILLS:
        Programming Languages: Python, JavaScript, TypeScript, Java, SQL
        Frameworks & Libraries: React.js, Node.js, FastAPI, Django, Spring Boot
        Databases: PostgreSQL, MongoDB, Redis
        Cloud & DevOps: AWS (EC2, S3, Lambda), Docker, Kubernetes, Jenkins, Git
        Tools: Git, JIRA, Confluence, Postman, VS Code
        
        CERTIFICATIONS:
        • AWS Certified Solutions Architect - Associate
        • Google Cloud Professional Data Engineer
        • Scrum Master Certified (SMC)
        
        ACHIEVEMENTS:
        • Received "Employee of the Year" award in 2022 for exceptional project delivery
        • Published 3 technical articles on Medium about microservices architecture
        • Open-source contributor with 50+ commits to popular repositories
        
        SOFT SKILLS:
        • Leadership & Team Management
        • Problem-solving & Analytical Thinking
        • Excellent Communication
        • Project Planning & Time Management
        • Adaptability & Continuous Learning
        """
        st.session_state.resume_text = sample_resume
        uploaded_file = None
    
    elif uploaded_file:
        with st.spinner("📄 Extracting text from resume..."):
            analyzer = ResumeAnalyzer(GROQ_API_KEY)
            resume_text = analyzer.extract_text_from_file(uploaded_file)
            if resume_text:
                st.session_state.resume_text = resume_text
                use_sample = False
    
    if analyze_clicked:
        if not st.session_state.resume_text:
            st.warning("⚠️ Please upload a resume file or use the sample resume")
            return
            
        with st.spinner("🤖 Analyzing with AI..."):
            analyzer = ResumeAnalyzer(GROQ_API_KEY)
            analysis_result = analyzer.analyze_resume_with_ai(st.session_state.resume_text)
            st.session_state.analysis_result = analysis_result
            
        with st.spinner("✍️ Generating improved summary..."):
            improved_summary = analyzer.generate_improved_resume_summary()
            st.session_state.improved_summary = improved_summary
    
    if use_sample and not st.session_state.analysis_result:
        st.info("📋 **Sample Resume Loaded** - Click 'Analyze Resume' to see AI analysis")
        with st.expander("📄 View Sample Resume Content"):
            st.text(sample_resume)
    
    if st.session_state.analysis_result:
        display_results(
            st.session_state.analysis_result,
            st.session_state.improved_summary
        )
    elif uploaded_file and not analyze_clicked:
        st.info("📄 **Resume Uploaded Successfully** - Click 'Analyze Resume' to begin AI analysis")

def display_results(analysis: Dict, improved_summary: str):
    """Display the analysis results in a beautiful UI"""
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "🔧 Skills Analysis", 
        "🎯 Job Recommendations", 
        "💡 Improvements", 
        "📥 Download"
    ])
    
    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_skills = len(analysis.get('skills', {}).get('technical', [])) + \
                          len(analysis.get('skills', {}).get('soft', [])) + \
                          len(analysis.get('skills', {}).get('tools', []))
            st.markdown(f"""
            <div class="metric-card">
                <h3>🛠️ Total Skills</h3>
                <h2>{total_skills}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>⭐ Strengths</h3>
                <h2>{len(analysis.get('strengths', []))}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h3>📈 Recommendations</h3>
                <h2>{len(analysis.get('job_role_recommendations', []))}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            avg_match = sum([job.get('match_percentage', 0) for job in analysis.get('job_role_recommendations', [])]) / \
                       max(len(analysis.get('job_role_recommendations', [])), 1)
            st.markdown(f"""
            <div class="metric-card">
                <h3>🎯 Avg. Match</h3>
                <h2>{avg_match:.0f}%</h2>
            </div>
            """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📋 Profile Summary")
            st.info(analysis.get('summary', 'No summary available'))
            
            st.markdown("### 🎓 Education Summary")
            st.text(analysis.get('education_summary', 'No education information found'))
        
        with col2:
            st.markdown("### 💼 Experience Summary")
            st.text(analysis.get('experience_summary', 'No experience information found'))
            
            st.markdown("### ⭐ Key Strengths")
            for strength in analysis.get('strengths', [])[:5]:
                st.success(f"✅ {strength}")
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🛠️ Technical Skills")
            for skill in analysis.get('skills', {}).get('technical', []):
                st.markdown(f'<span class="skill-tag strength-tag">{skill}</span>', unsafe_allow_html=True)
            
            st.markdown("### 🛠️ Tools & Technologies")
            for tool in analysis.get('skills', {}).get('tools', []):
                st.markdown(f'<span class="skill-tag job-match-tag">{tool}</span>', unsafe_allow_html=True)
        
        with col2:
            st.markdown("### 🤝 Soft Skills")
            for skill in analysis.get('skills', {}).get('soft', []):
                st.markdown(f'<span class="skill-tag">{skill}</span>', unsafe_allow_html=True)
            
            if analysis.get('weaknesses'):
                st.markdown("### ⚠️ Areas for Development")
                for weakness in analysis.get('weaknesses', []):
                    st.markdown(f'<span class="skill-tag weakness-tag">{weakness}</span>', unsafe_allow_html=True)
        
        if analysis.get('skills'):
            skill_categories = ['Technical', 'Soft', 'Tools']
            skill_counts = [
                len(analysis['skills'].get('technical', [])),
                len(analysis['skills'].get('soft', [])),
                len(analysis['skills'].get('tools', []))
            ]
            
            fig = go.Figure(data=[go.Bar(
                x=skill_categories,
                y=skill_counts,
                marker_color=['#667eea', '#764ba2', '#48bb78']
            )])
            fig.update_layout(
                title="Skill Distribution",
                xaxis_title="Skill Category",
                yaxis_title="Number of Skills",
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        jobs = analysis.get('job_role_recommendations', [])
        
        if not jobs:
            st.info("No specific job recommendations available.")
        else:
            for i, job in enumerate(jobs, 1):
                match_percentage = job.get('match_percentage', 0)
                
                with st.container():
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"### {job.get('role', 'Unknown Role')}")
                    with col2:
                        st.markdown(f"### **{match_percentage}%** Match")
                    
                    st.progress(match_percentage / 100)
                    
                    st.write(f"**Why this role fits:** {job.get('reason', 'No reason provided')}")
                    
                    if match_percentage < 90:
                        st.info(f"💡 To improve your match for this role by {100-match_percentage}%, consider focusing on relevant skills and experiences.")
                    
                    st.markdown("---")
        
        if jobs:
            job_names = [job.get('role', f'Job {i}') for i, job in enumerate(jobs)]
            match_percentages = [job.get('match_percentage', 0) for job in jobs]
            
            fig = go.Figure(data=[go.Bar(
                x=match_percentages,
                y=job_names,
                orientation='h',
                marker_color=['#667eea' if p >= 80 else '#764ba2' if p >= 60 else '#e53e3e' for p in match_percentages]
            )])
            fig.update_layout(
                title="Job Role Match Scores",
                xaxis_title="Match Percentage",
                yaxis_title="Job Roles",
                template="plotly_white",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.markdown("### 🔧 AI-Suggested Improvements")
        
        improvements = analysis.get('improvement_suggestions', [])
        
        if not improvements:
            st.info("No specific improvement suggestions available.")
        else:   
            high_priority = [imp for imp in improvements if imp.get('priority') == 'high']
            medium_priority = [imp for imp in improvements if imp.get('priority') == 'medium']
            low_priority = [imp for imp in improvements if imp.get('priority') == 'low']
            
            if high_priority:
                st.markdown("#### 🚨 High Priority Improvements")
                for imp in high_priority:
                    with st.container():
                        st.markdown(f"""
                        <div class="improvement-card">
                            <strong>{imp.get('area', 'Unknown Area')}</strong><br>
                            {imp.get('suggestion', 'No suggestion provided')}
                        </div>
                        """, unsafe_allow_html=True)
            
            if medium_priority:
                st.markdown("#### ⚠️ Medium Priority Improvements")
                for imp in medium_priority:
                    with st.container():
                        st.markdown(f"""
                        <div class="improvement-card">
                            <strong>{imp.get('area', 'Unknown Area')}</strong><br>
                            {imp.get('suggestion', 'No suggestion provided')}
                        </div>
                        """, unsafe_allow_html=True)
            
            if low_priority:
                st.markdown("#### 💡 Low Priority Improvements")
                for imp in low_priority:
                    with st.container():
                        st.markdown(f"""
                        <div class="improvement-card">
                            <strong>{imp.get('area', 'Unknown Area')}</strong><br>
                            {imp.get('suggestion', 'No suggestion provided')}
                        </div>
                        """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### ✨ AI-Enhanced Professional Summary")
        
        if improved_summary:
            st.text_area(
                "Improved Summary:",
                improved_summary,
                height=250,
                key="improved_summary_display",
                label_visibility="collapsed"
            )
            
            col1, col2 = st.columns([1, 5])
            with col1:
                if st.button("🔄 Regenerate Summary"):
                    with st.spinner("Generating new summary..."):
                        analyzer = ResumeAnalyzer(GROQ_API_KEY)
                        new_summary = analyzer.generate_improved_resume_summary()
                        if new_summary:
                            st.session_state.improved_summary = new_summary
                            st.rerun()
        else:
            st.info("No improved summary generated.")
    
    with tab5:
        st.markdown("### 📥 Download Improved Resume Summary")
        
        if not improved_summary:
            st.info("No improved summary available for download. Please generate analysis first.")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"improved_resume_summary_{timestamp}.txt"
        
        file_content = f"""
AI-ENHANCED RESUME SUMMARY
Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
============================================================

PROFESSIONAL SUMMARY:
{improved_summary}

============================================================
ORIGINAL ANALYSIS INSIGHTS:
============================================================

KEY STRENGTHS:
{chr(10).join(['• ' + s for s in analysis.get('strengths', [])])}

AREAS FOR IMPROVEMENT:
{chr(10).join(['• ' + s.get('area', '') + ': ' + s.get('suggestion', '') for s in analysis.get('improvement_suggestions', [])])}

RECOMMENDED JOB ROLES:
{chr(10).join(['• ' + j.get('role', '') + f" ({j.get('match_percentage', 0)}% match): " + j.get('reason', '') for j in analysis.get('job_role_recommendations', [])])}

SKILLS INVENTORY:
Technical: {', '.join(analysis.get('skills', {}).get('technical', []))}
Soft: {', '.join(analysis.get('skills', {}).get('soft', []))}
Tools: {', '.join(analysis.get('skills', {}).get('tools', []))}
        """
        
        b64_content = base64.b64encode(file_content.encode()).decode()
        href = f'<a href="data:file/txt;base64,{b64_content}" download="{filename}" class="stButton download-btn">📥 Download Improved Summary</a>'
        st.markdown(href, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 📊 Export Options")
        
        col1, col2 = st.columns(2)
        
        with col1:
            json_data = {
                "analysis": analysis,
                "improved_summary": improved_summary,
                "generated_date": datetime.now().isoformat()
            }
            json_b64 = base64.b64encode(json.dumps(json_data, indent=2).encode()).decode()
            json_href = f'<a href="data:application/json;base64,{json_b64}" download="resume_analysis_{timestamp}.json">📄 Export as JSON</a>'
            st.markdown(json_href, unsafe_allow_html=True)
        
        with col2:
            if analysis.get('skills'):
                skills_data = []
                for category, skills in analysis['skills'].items():
                    for skill in skills:
                        skills_data.append({"category": category, "skill": skill})
                
                if skills_data:
                    df = pd.DataFrame(skills_data)
                    csv = df.to_csv(index=False)
                    csv_b64 = base64.b64encode(csv.encode()).decode()
                    csv_href = f'<a href="data:file/csv;base64,{csv_b64}" download="skills_inventory_{timestamp}.csv">📊 Export Skills as CSV</a>'
                    st.markdown(csv_href, unsafe_allow_html=True)

def main():
    """Main application entry point"""
    create_dashboard()
    
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col2:
        st.markdown(
            "<p style='text-align: center; color: #666;'>"
            "Built with ❤️ using Streamlit & Groq AI<br>"
            "Upload your resume for personalized career insights"
            "</p>",
            unsafe_allow_html=True
        )

if __name__ == "__main__":
    if GROQ_API_KEY == "YOUR_GROQ_API_KEY_HERE":
        st.error("""
        ## ⚠️ API Key Configuration Required
        
        Please update the GROQ_API_KEY variable in the code with your actual API key.
        
        Steps:
        1. Get your API key from https://console.groq.com
        2. Open the Python file
        3. Replace `"YOUR_GROQ_API_KEY_HERE"` with your actual key
        4. Save and restart the application
        
        Example:
        ```python
        GROQ_API_KEY = "gsk_1234567890abcdef"
        ```
        """)
    else:
        main()