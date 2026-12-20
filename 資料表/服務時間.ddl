CREATE TABLE public.服務時間 (
	id serial4 NOT NULL,
	時間 varchar(3) NOT NULL,
	CONSTRAINT 服務時間_pkey PRIMARY KEY (id),
	CONSTRAINT 服務時間_時間_key UNIQUE ("時間")
);
