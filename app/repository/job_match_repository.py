
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import JobMatchAnalysis


class JobMatchRepository:
    def __init__(self, db: Session):
        self.db = db

    def save_analysis(
        self,
        user_id: int,
        resume_filename: str,
        job_title: str,
        match_percentage: float,
        analysis_data: str
    ) -> JobMatchAnalysis:
        analysis = JobMatchAnalysis(
            user_id=user_id,
            resume_filename=resume_filename,
            job_title=job_title,
            match_percentage=match_percentage,
            analysis_data=analysis_data
        )
        self.db.add(analysis)
        self.db.commit()
        self.db.refresh(analysis)
        return analysis

    def get_all_for_user(self, user_id: int) -> list[JobMatchAnalysis]:
        stmt = select(JobMatchAnalysis).where(JobMatchAnalysis.user_id == user_id).order_by(JobMatchAnalysis.timestamp.desc())
        return list(self.db.scalars(stmt).all())

    def get_by_id(self, analysis_id: int, user_id: int) -> JobMatchAnalysis | None:
        stmt = select(JobMatchAnalysis).where(
            JobMatchAnalysis.id == analysis_id,
            JobMatchAnalysis.user_id == user_id,
        )
        return self.db.scalars(stmt).first()
