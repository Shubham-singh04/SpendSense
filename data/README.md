# data/

The datasets are not included in the code package. Generate them (reproducible, fixed seeds):

    python scripts/generate_synthetic_data.py

This creates:
- `users.csv` - demo logins (salted hashes; password = username + `@123`)
- `users/<username>/transactions.csv` - one dataset per demo user (arjun, priya, rahul, ananya, kiran, meera)
- `users/<username>/category_corrections.csv` - that user's saved category corrections (header only at first)
- `sample_upload.csv` and `test_uploads/edge_*.csv` - files for trying the upload page

All of it is SYNTHETIC. `.gitignore` keeps the generated files out of Git.
