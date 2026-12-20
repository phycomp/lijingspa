CREATE TABLE public.服務價格 (
	id serial4 NOT NULL,
	價格 varchar(5) NOT NULL,
	CONSTRAINT 服務價格_pkey PRIMARY KEY (id),
	CONSTRAINT 服務價格_價格_key UNIQUE ("價格")
);
