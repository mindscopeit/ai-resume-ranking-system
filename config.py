# config.py

THRESHOLD = 100
DATABASE_PATH = "resumes.db"
MODEL_PATH = "resume_ranker_model.pkl"
TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
COHERE_MODEL = "embed-english-v3.0"
EMBEDDING_CACHE_SIZE = 1000
SUPPORTED_EXTENSIONS = [".txt", ".pdf", ".docx"]

SKILLS_LIST = [
    'python', 'java', 'sql', 'machine learning', 'deep learning', 'data analysis',
    'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'tensorflow', 'pytorch',
    'excel', 'powerpoint', 'word', 'tableau', 'power bi', 'spark', 'hadoop',
    'javascript', 'react', 'angular', 'node.js', 'c++', 'c#', 'ruby',
    'php', 'html', 'css', 'git', 'linux', 'agile', 'scrum', 'project management',
    'communication', 'leadership', 'problem solving', 'teamwork'
]

CERTIFICATIONS_LIST = [
    'aws certified', 'pmp', 'cissp', 'scrum master', 'comptia',
    'microsoft certified', 'google certified', 'oracle certified',
    'ccna', 'ceh', 'itil', 'six sigma'
]