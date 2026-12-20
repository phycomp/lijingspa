CREATE TABLE public.全服務 (
	id serial4 NOT NULL,
	分類_id int4 NULL,
	項目_id int4 NULL,
	時間_id int4 NULL,
	幸福價_id int4 NULL,
	服務價_id int4 NULL,
	備註 varchar(200) NULL,
	CONSTRAINT 全服務_pkey PRIMARY KEY (id),
	CONSTRAINT 全服務_分類_id_fkey FOREIGN KEY (分類_id) REFERENCES public.服務分類(id),
	CONSTRAINT 全服務_幸福價_id_fkey FOREIGN KEY (幸福價_id) REFERENCES public.服務價格(id),
	CONSTRAINT 全服務_時間_id_fkey FOREIGN KEY (時間_id) REFERENCES public.服務時間(id),
	CONSTRAINT 全服務_服務價_id_fkey FOREIGN KEY (服務價_id) REFERENCES public.服務價格(id),
	CONSTRAINT 全服務_項目_id_fkey FOREIGN KEY (項目_id) REFERENCES public.服務項目(id)
);
