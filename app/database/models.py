from datetime import datetime

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, Numeric, String, Text
from sqlalchemy.orm import relationship

from app.database.connection import Base


class User(Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(100), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    interviews = relationship('Interview', back_populates='user', cascade='all, delete-orphan')
    resume_analyses = relationship('ResumeAnalysis', back_populates='user', cascade='all, delete-orphan')
    job_match_analyses = relationship('JobMatchAnalysis', back_populates='user', cascade='all, delete-orphan')
    star_evaluations = relationship('STAREvaluation', back_populates='user', cascade='all, delete-orphan')


class Interview(Base):
    """ORM Model representing a complete interview session snapshot."""
    __tablename__ = "interviews"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(50), unique=True, index=True, nullable=False)
    user_id = Column(Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    user = relationship('User', back_populates='interviews')
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    role = Column(String(100), nullable=False)
    difficulty = Column(String(50), nullable=False)
    resume_filename = Column(String(255), nullable=True)
    overall_score = Column(Float, nullable=False)
    recommendation_status = Column(String(50), nullable=False)
    question_count = Column(Integer, default=0, nullable=False)
    requested_question_count = Column(Integer, nullable=True)

    # Competency average snapshots for immediate analytics queries
    avg_technical = Column(Float, default=0.0, nullable=False)
    avg_communication = Column(Float, default=0.0, nullable=False)
    avg_problem_solving = Column(Float, default=0.0, nullable=False)
    avg_confidence = Column(Float, default=0.0, nullable=False)
    avg_relevance = Column(Float, default=0.0, nullable=False)
    scoring_version = Column(String(20), nullable=True)

    # Relationships
    questions = relationship(
        "QuestionEvaluation",
        back_populates="interview",
        cascade="all, delete-orphan",
        passive_deletes=True
    )


class QuestionEvaluation(Base):
    """ORM Model representing the evaluation of an individual question within an interview."""
    __tablename__ = "question_evaluations"

    id = Column(Integer, primary_key=True, index=True)
    interview_id = Column(Integer, ForeignKey("interviews.id", ondelete="CASCADE"), nullable=False)
    question_index = Column(Integer, nullable=False)
    question_text = Column(Text, nullable=False)
    candidate_answer = Column(Text, nullable=False)

    # Individual dimension scores (2 decimal places, float at ORM boundary)
    technical_score = Column(Numeric(4, 2, asdecimal=False), nullable=False)
    communication_score = Column(Numeric(4, 2, asdecimal=False), nullable=False)
    problem_solving_score = Column(Numeric(4, 2, asdecimal=False), nullable=False)
    confidence_score = Column(Numeric(4, 2, asdecimal=False), nullable=False)
    relevance_score = Column(Numeric(4, 2, asdecimal=False), nullable=False)

    # AI Summary
    summary = Column(Text, nullable=False)

    # Optional Q2 adaptive-engine & provenance metadata (NULL for legacy rows).
    # Note: `competency` stores the question domain from app.data.question_bank.COMPETENCIES,
    # distinct from the 5 numeric evaluation scoring dimensions above.
    question_source = Column(String(40), nullable=True)
    question_category = Column(String(40), nullable=True)
    question_id = Column(String(64), nullable=True)
    competency = Column(String(40), nullable=True)
    difficulty = Column(String(20), nullable=True)
    evaluation_source = Column(String(40), nullable=True)
    evaluation_status = Column(String(40), nullable=True)

    # Relationships
    interview = relationship("Interview", back_populates="questions")
    bullets = relationship(
        "FeedbackBullet",
        back_populates="question",
        cascade="all, delete-orphan",
        passive_deletes=True
    )


class FeedbackBullet(Base):
    """ORM Model representing specific strengths, weaknesses, or improvements for a question."""
    __tablename__ = "feedback_bullets"

    id = Column(Integer, primary_key=True, index=True)
    question_id = Column(Integer, ForeignKey("question_evaluations.id", ondelete="CASCADE"), nullable=False)
    bullet_type = Column(String(20), nullable=False)  # 'strength', 'weakness', 'improvement'
    content = Column(Text, nullable=False)

    # Relationships
    question = relationship("QuestionEvaluation", back_populates="bullets")


class ResumeAnalysis(Base):
    """ORM Model representing a resume evaluation."""
    __tablename__ = 'resume_analyses'

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    resume_filename = Column(String(255), nullable=False)
    ats_score = Column(Float, nullable=False)
    quality_score = Column(Float, nullable=False)
    analysis_data = Column(Text, nullable=False) # JSON string of all the analysis details

    user = relationship('User', back_populates='resume_analyses')


class JobMatchAnalysis(Base):
    """ORM Model representing a resume compared against a job description."""
    __tablename__ = 'job_match_analyses'

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    resume_filename = Column(String(255), nullable=False)
    job_title = Column(String(255), nullable=False)
    match_percentage = Column(Float, nullable=False)
    analysis_data = Column(Text, nullable=False) # JSON string of all the match details

    user = relationship('User', back_populates='job_match_analyses')


class STAREvaluation(Base):
    """ORM Model representing a saved behavioral STAR evaluation and model rewrite."""
    __tablename__ = 'star_evaluations'

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    question = Column(Text, nullable=False)
    candidate_answer = Column(Text, nullable=False)
    situation_score = Column(Numeric(4, 2, asdecimal=False), nullable=False)
    task_score = Column(Numeric(4, 2, asdecimal=False), nullable=False)
    action_score = Column(Numeric(4, 2, asdecimal=False), nullable=False)
    result_score = Column(Numeric(4, 2, asdecimal=False), nullable=False)
    overall_score = Column(Integer, nullable=False)
    rewritten_star_response = Column(Text, nullable=False)
    evaluation_data = Column(Text, nullable=False)  # JSON string of all feedbacks & improvements

    user = relationship('User', back_populates='star_evaluations')
