"""Constants for the Mock Interview AI application."""

# Available interview roles
INTERVIEW_ROLES = [
    "Software Engineer",
    "Frontend Developer",
    "Backend Developer",
    "Data Analyst",
    "AI/ML Engineer"
]

# Difficulty levels
DIFFICULTY_LEVELS = [
    "Beginner",
    "Intermediate",
    "Advanced"
]

# Timer options (in minutes)
TIMER_OPTIONS = [1, 2, 5, 10]

# Configurable interview length options
INTERVIEW_LENGTH_OPTIONS = [5, 10, 15]
DEFAULT_INTERVIEW_LENGTH = 10

# Canonical 5 scoring dimensions (equal weight)
SCORING_DIMENSIONS = [
    "technical_score",
    "communication_score",
    "problem_solving",
    "confidence",
    "relevance_score",
]

# Legacy 4 scoring dimensions (for records where relevance_score key is absent)
LEGACY_SCORING_DIMENSIONS = [
    "technical_score",
    "communication_score",
    "problem_solving",
    "confidence",
]

# Scoring version markers (database migration deferred to a later stage)
SCORING_VERSION_LEGACY_4DIM = "v1_4dim"
SCORING_VERSION_5DIM = "v2_5dim"

# Minimum and maximum score for each dimension
MIN_SCORE = 0
MAX_SCORE = 10
