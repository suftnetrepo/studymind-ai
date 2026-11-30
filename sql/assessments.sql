-- GCSE assessments: two NEW tables. Additive and backward compatible: nothing existing is altered.
-- The app also creates these on startup (Base.metadata.create_all); this file is for applying them deliberately beforehand.
-- Rollback: DROP TABLE assessment_questions; DROP TABLE assessments;

BEGIN;

CREATE TABLE IF NOT EXISTS assessments (
	id UUID NOT NULL, 
	user_id UUID NOT NULL, 
	module_id UUID NOT NULL, 
	client_request_id VARCHAR(64), 
	title VARCHAR(255) NOT NULL, 
	scope VARCHAR(16) NOT NULL, 
	topics JSONB NOT NULL, 
	tier VARCHAR(16), 
	question_types JSONB NOT NULL, 
	question_count INTEGER NOT NULL, 
	time_limit_minutes INTEGER, 
	status VARCHAR(16) NOT NULL, 
	scheduled_for TIMESTAMP WITH TIME ZONE, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	started_at TIMESTAMP WITH TIME ZONE, 
	deadline_at TIMESTAMP WITH TIME ZONE, 
	submitted_at TIMESTAMP WITH TIME ZONE, 
	marks_awarded FLOAT, 
	marks_available INTEGER, 
	score FLOAT, 
	result JSONB, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_assessments_user_request UNIQUE (user_id, client_request_id), 
	FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE, 
	FOREIGN KEY(module_id) REFERENCES modules (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS ix_assessments_user_module ON assessments (user_id, module_id);

CREATE TABLE IF NOT EXISTS assessment_questions (
	id UUID NOT NULL, 
	assessment_id UUID NOT NULL, 
	position INTEGER NOT NULL, 
	qtype VARCHAR(16) NOT NULL, 
	topic_id VARCHAR(64), 
	topic_title VARCHAR(255), 
	question TEXT NOT NULL, 
	options JSONB, 
	max_marks INTEGER NOT NULL, 
	correct_answer TEXT, 
	mark_scheme JSONB, 
	explanation TEXT, 
	worked_solution TEXT, 
	answer TEXT, 
	answered_at TIMESTAMP WITH TIME ZONE, 
	marks_awarded FLOAT, 
	verdict VARCHAR(16), 
	feedback TEXT, 
	marking_method VARCHAR(16), 
	PRIMARY KEY (id), 
	CONSTRAINT uq_assessment_question_position UNIQUE (assessment_id, position), 
	FOREIGN KEY(assessment_id) REFERENCES assessments (id) ON DELETE CASCADE
);


COMMIT;
